"""Map a model prediction onto a consumption risk tier.

Kept deliberately separate from the model and free of any inference dependency,
so the safety logic can be unit tested exhaustively without loading weights.

Two rules govern everything here:

1. Green is the hardest tier to reach. It requires a confident prediction, an
   in-distribution input, and a knowledge base entry that is explicitly benign.
   Every other path resolves to orange, red, or inconclusive.
2. An unrecognised class never resolves to green. A model that has never seen
   an organism is not evidence that the organism is safe.
"""

import json

GREEN = 'green'
ORANGE = 'orange'
RED = 'red'
INCONCLUSIVE = 'inconclusive'

# Ordered least to most severe. Used for worst-wins aggregation.
TIER_SEVERITY = {GREEN: 0, ORANGE: 1, RED: 2}

TIER_LABEL = {
    GREEN: 'Low concern',
    ORANGE: 'Treat before use',
    RED: 'Unsafe',
    INCONCLUSIVE: 'Inconclusive',
}

TIER_HEADLINE = {
    GREEN: 'No organism of concern identified',
    ORANGE: 'Contamination indicators present',
    RED: 'Hazardous organism identified',
    INCONCLUSIVE: 'Unable to identify this sample',
}

# A secondary prediction this likely still counts toward the tier. Deliberately
# low: if the model thinks there is a one-in-five chance of E. coli, that
# belongs in the verdict even when something benign ranks first.
SECONDARY_WEIGHT = 0.20


class RiskAssessor:
    def __init__(self, knowledge_path='knowledge/taxa.json',
                 confidence_threshold=0.55, energy_threshold=-2.0):
        with open(knowledge_path) as fh:
            kb = json.load(fh)

        self.taxa = kb['taxa']
        self.disclaimer = kb['disclaimer']
        self.tier_rationale = kb['tier_rationale']
        self.version = kb['version']
        self.confidence_threshold = confidence_threshold
        self.energy_threshold = energy_threshold

    def coverage(self, classes):
        """Class names present in the model but missing from the knowledge base.

        Those classes are still predictable; they just resolve to orange. Worth
        surfacing at startup so the gap is visible rather than silent.
        """
        return [name for name in classes if name not in self.taxa]

    def tier_for_class(self, class_name):
        """Tier for a single class. Unknown classes are orange, never green."""
        entry = self.taxa.get(class_name)
        return entry['tier'] if entry else ORANGE

    def assess(self, predictions, energy=None):
        """Produce a tier and explanation from ranked predictions.

        Args:
            predictions: list of ``{'class_name': str, 'confidence': float}``,
                ordered most to least likely, with calibrated probabilities.
            energy: energy-based OOD score, if available. Higher means further
                from the training distribution.

        Returns:
            dict with tier, labels, explanation text, and the reasons behind it.
        """
        if not predictions:
            return self._inconclusive('No prediction was produced for this image.')

        top = predictions[0]
        confidence = top['confidence']
        class_name = top['class_name']

        if energy is not None and energy > self.energy_threshold:
            return self._inconclusive(
                'This image does not resemble the microscopy the model was '
                'trained on. Check focus, lighting, and magnification, then '
                'capture again.',
                predictions=predictions, confidence=confidence, energy=energy,
            )

        if confidence < self.confidence_threshold:
            return self._inconclusive(
                f'The strongest match reached only {confidence:.0%} confidence, '
                f'below the {self.confidence_threshold:.0%} threshold required '
                'to report a result. No tier is being asserted.',
                predictions=predictions, confidence=confidence, energy=energy,
            )

        # Worst-wins across every candidate that is plausible enough to matter.
        considered = [
            p for p in predictions
            if p['confidence'] >= SECONDARY_WEIGHT or p is top
        ]
        tier = max(
            (self.tier_for_class(p['class_name']) for p in considered),
            key=lambda t: TIER_SEVERITY[t],
        )

        entry = self.taxa.get(class_name)
        reasons = []

        # A driver other than the top prediction is the whole point of
        # worst-wins, so name it explicitly rather than leaving the user to
        # wonder why a benign organism produced a red tier.
        driver = next(
            (p for p in considered
             if self.tier_for_class(p['class_name']) == tier
             and p['class_name'] != class_name),
            None,
        )
        if driver and TIER_SEVERITY[tier] > TIER_SEVERITY[self.tier_for_class(class_name)]:
            driver_entry = self.taxa.get(driver['class_name'])
            driver_label = driver_entry['name'] if driver_entry else driver['class_name']
            reasons.append(
                f'Tier raised by a secondary match: {driver_label} '
                f'at {driver["confidence"]:.0%} confidence.'
            )

        if entry is None:
            reasons.append(
                'This organism is not in the knowledge base, so it defaults to '
                '"treat before use" rather than being assumed safe.'
            )
            explanation = (
                f'The model identified this as {class_name}, but there is no '
                'vetted entry for it, so no health assessment can be given. '
                'Treat the water before use and confirm with laboratory testing.'
            )
            organism = {'name': class_name, 'known': False}
        else:
            explanation = self._explain(entry, confidence, tier)
            organism = {
                'name': entry['name'],
                'common': entry['common'],
                'gram': entry['gram'],
                'morphology': entry['morphology'],
                'waterborne': entry['waterborne'],
                'known': True,
            }

        if tier == GREEN:
            reasons.append(
                'Green reflects the identified organism only. This model cannot '
                'see viruses, chemical contaminants, or most bacteria.'
            )

        return {
            'tier': tier,
            'tier_label': TIER_LABEL[tier],
            'headline': TIER_HEADLINE[tier],
            'class_name': class_name,
            'confidence': confidence,
            'organism': organism,
            'explanation': explanation,
            'reasons': reasons,
            'predictions': predictions,
            'energy': energy,
            'disclaimer': self.disclaimer,
        }

    def _explain(self, entry, confidence, tier):
        """Compose the panel text from vetted knowledge base fields only.

        No sentence here is generated; every clause comes from a reviewed entry.
        That is the point of using a curated base for a health-adjacent claim.
        """
        parts = [entry['summary'], entry['risk'], entry['consumption']]

        if confidence < 0.75:
            parts.append(
                f'This identification is moderately confident ({confidence:.0%}). '
                'Capture a second field of view to confirm.'
            )

        return ' '.join(parts)

    def _inconclusive(self, explanation, predictions=None,
                      confidence=None, energy=None):
        return {
            'tier': INCONCLUSIVE,
            'tier_label': TIER_LABEL[INCONCLUSIVE],
            'headline': TIER_HEADLINE[INCONCLUSIVE],
            'class_name': None,
            'confidence': confidence,
            'organism': None,
            'explanation': explanation,
            'reasons': [
                'An uncertain reading is reported as inconclusive rather than '
                'resolved to a tier, because a wrong "safe" result is the one '
                'failure with real consequences.'
            ],
            'predictions': predictions or [],
            'energy': energy,
            'disclaimer': self.disclaimer,
        }
