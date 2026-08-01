"""Tests for the tier logic.

This is the safety-critical part of the system, and it is pure -- no model, no
weights -- so it can be tested exhaustively. The bias under test throughout is
that a wrong "safe" verdict is the only failure with real consequences.
"""

import pytest

from src.inference.risk import GREEN, INCONCLUSIVE, ORANGE, RED, RiskAssessor


@pytest.fixture
def assessor():
    return RiskAssessor('knowledge/taxa.json', confidence_threshold=0.55,
                        energy_threshold=-2.0)


def preds(*pairs):
    return [{'class_name': name, 'confidence': conf} for name, conf in pairs]


class TestKnowledgeBase:
    def test_every_entry_has_a_valid_tier(self, assessor):
        for name, entry in assessor.taxa.items():
            assert entry['tier'] in (GREEN, ORANGE, RED), name

    def test_every_entry_explains_consumption(self, assessor):
        for name, entry in assessor.taxa.items():
            assert entry['consumption'].strip(), name
            assert entry['risk'].strip(), name

    def test_knowledge_base_covers_every_dibas_class(self, assessor):
        """Every DiBaS species is a named organism, so all must be described."""
        from src.data.manifest import load_classes
        dibas = [c for c in load_classes('data/classes.json')
                 if c.startswith('dibas/')]
        missing = assessor.coverage(dibas)
        assert missing == [], f'DiBaS classes with no knowledge entry: {missing}'

    def test_uncovered_classes_resolve_to_orange(self, assessor):
        """EMDS-7 ships group codes (G001..G041), not species names.

        The published code-to-species mapping is not distributed with the data,
        and guessing it in a tool that speaks to drinking-water safety is not
        defensible. Those classes are therefore predictable but undescribed,
        which must mean 'treat before use' -- never 'safe'.
        """
        from src.data.manifest import load_classes
        for name in assessor.coverage(load_classes('data/classes.json')):
            assert assessor.tier_for_class(name) == ORANGE, name

    def test_no_cultured_bacterium_is_green(self, assessor):
        """Recovering any DiBaS organism from drinking water means contamination,
        whether or not that particular species is pathogenic."""
        green_bacteria = [
            name for name, e in assessor.taxa.items()
            if e['source'] == 'dibas' and e['tier'] == GREEN
        ]
        assert green_bacteria == []


class TestAbstain:
    def test_low_confidence_is_inconclusive_not_green(self, assessor):
        result = assessor.assess(preds(('emds7/Rotifera', 0.40)))
        assert result['tier'] == INCONCLUSIVE

    def test_high_energy_is_inconclusive(self, assessor):
        """An out-of-distribution image must abstain even at high confidence."""
        result = assessor.assess(preds(('emds7/Rotifera', 0.99)), energy=10.0)
        assert result['tier'] == INCONCLUSIVE

    def test_empty_predictions_are_inconclusive(self, assessor):
        assert assessor.assess([])['tier'] == INCONCLUSIVE

    def test_inconclusive_asserts_no_organism(self, assessor):
        result = assessor.assess(preds(('emds7/Rotifera', 0.10)))
        assert result['organism'] is None
        assert result['class_name'] is None


class TestTierMapping:
    def test_benign_organism_is_green(self, assessor):
        result = assessor.assess(preds(('emds7/Rotifera', 0.95)), energy=-20.0)
        assert result['tier'] == GREEN

    def test_faecal_indicator_is_red(self, assessor):
        result = assessor.assess(preds(('dibas/Escherichia.coli', 0.95)), energy=-20.0)
        assert result['tier'] == RED

    def test_toxin_producer_is_red(self, assessor):
        result = assessor.assess(preds(('emds7/Gonyaulax', 0.95)), energy=-20.0)
        assert result['tier'] == RED

    def test_unknown_class_is_orange_never_green(self, assessor):
        result = assessor.assess(preds(('emds7/NotARealOrganism', 0.99)), energy=-20.0)
        assert result['tier'] == ORANGE
        assert result['organism']['known'] is False

    def test_green_result_states_its_own_limits(self, assessor):
        result = assessor.assess(preds(('emds7/Rotifera', 0.95)), energy=-20.0)
        assert any('cannot see' in r for r in result['reasons'])


class TestWorstWins:
    def test_secondary_pathogen_raises_the_tier(self, assessor):
        """A benign top match must not mask a plausible pathogen behind it."""
        result = assessor.assess(
            preds(('emds7/Rotifera', 0.60), ('dibas/Escherichia.coli', 0.35)),
            energy=-20.0,
        )
        assert result['tier'] == RED

    def test_raised_tier_names_the_organism_responsible(self, assessor):
        result = assessor.assess(
            preds(('emds7/Rotifera', 0.60), ('dibas/Escherichia.coli', 0.35)),
            energy=-20.0,
        )
        assert any('Escherichia coli' in r for r in result['reasons'])

    def test_negligible_secondary_does_not_raise_the_tier(self, assessor):
        result = assessor.assess(
            preds(('emds7/Rotifera', 0.94), ('dibas/Escherichia.coli', 0.02)),
            energy=-20.0,
        )
        assert result['tier'] == GREEN


class TestExplanation:
    def test_explanation_is_drawn_from_the_knowledge_base(self, assessor):
        result = assessor.assess(preds(('dibas/Escherichia.coli', 0.95)), energy=-20.0)
        entry = assessor.taxa['dibas/Escherichia.coli']
        assert entry['summary'] in result['explanation']
        assert entry['consumption'] in result['explanation']

    def test_moderate_confidence_prompts_a_recapture(self, assessor):
        result = assessor.assess(preds(('emds7/Rotifera', 0.65)), energy=-20.0)
        assert 'second field of view' in result['explanation']

    def test_every_result_carries_the_disclaimer(self, assessor):
        for p, e in [(preds(('emds7/Rotifera', 0.95)), -20.0),
                     (preds(('emds7/Rotifera', 0.10)), -20.0),
                     ([], None)]:
            assert 'not a potability test' in assessor.assess(p, energy=e)['disclaimer']
