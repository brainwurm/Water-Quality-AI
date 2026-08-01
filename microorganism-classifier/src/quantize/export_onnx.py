"""Export the trained model to ONNX and verify numerical parity.

ONNX is the handoff point to quantization and to whatever runtime eventually
serves the model. The parity assertion matters: a silently wrong export
produces a model that runs fine and predicts nonsense, and that is far harder
to diagnose after quantization has been layered on top.
"""

import numpy as np
import onnx
import torch


def export(model, out_path, img_size=224, opset=17, device='cpu', check=True):
    model = model.to(device).eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)

    torch.onnx.export(
        model, dummy, out_path,
        input_names=['input'],
        output_names=['logits'],
        # Dynamic batch only. Height and width stay fixed because the
        # positional embedding is sized for a specific token grid.
        dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    onnx.checker.check_model(onnx.load(out_path))
    print(f'exported {out_path} (opset {opset})')

    if check:
        verify_parity(model, out_path, img_size, device)

    return out_path


def verify_parity(model, onnx_path, img_size=224, device='cpu',
                  tol=1e-3, batch=8):
    """Confirm the ONNX graph reproduces the PyTorch outputs.

    The tolerance is deliberately loose. Summation order differs between the
    two runtimes, so a transformer's logits diverge by ~1e-4 in float32 even
    when the export is perfectly faithful. What a broken export actually looks
    like is disagreeing predictions or diffs orders of magnitude larger, so
    argmax agreement is the check that carries the weight here.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    x = torch.randn(batch, 3, img_size, img_size, device=device)

    with torch.no_grad():
        torch_out = model(x).cpu().numpy()
    onnx_out = session.run(None, {'input': x.cpu().numpy()})[0]

    max_diff = float(np.abs(torch_out - onnx_out).max())
    disagreements = int((torch_out.argmax(1) != onnx_out.argmax(1)).sum())

    print(f'parity: max abs diff {max_diff:.2e}, '
          f'prediction disagreements {disagreements}/{batch}')

    if disagreements:
        raise AssertionError(
            f'ONNX and PyTorch disagree on {disagreements}/{batch} predictions. '
            'The export is not faithful; do not quantize this graph.'
        )
    if max_diff > tol:
        raise AssertionError(
            f'ONNX output diverges from PyTorch by {max_diff:.2e}, beyond the '
            f'{tol:.0e} float32-noise tolerance. Inspect the export.'
        )

    return max_diff
