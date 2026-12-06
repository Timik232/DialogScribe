# GigaAM v4 VAD weights (`gigaam_vad_v4.pt`)

Tensor-only `state_dict` of the voice activity detector published with
[GigaAM v4](https://github.com/salute-developers/GigaAM) (SberDevices, MIT — see
`LICENSE.gigaam`): 178 tensors, 1 339 777 parameters, 5 416 619 bytes.

| | |
|---|---|
| source | `https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/vad.ckpt` (model `vad`, gigaam 1.0.0) |
| source sha256 | `b0673c0184bc30c4839e6e878d1a9d70c86fa538a29e55b24c382ddcb9afb2bf` |
| packaged sha256 | `a6e6955f64a0822091cfa9d041291755bc6cf5ad3f6e1b70d8e0c6682da60ef0` (checked at load) |

The original `.ckpt` wraps the tensors in an `omegaconf.DictConfig`, which
`torch.load(weights_only=True)` rejects; this file is the bare `state_dict`, so
the service loads it without unpickling arbitrary objects and without the
`gigaam` package (hydra/omegaconf/onnxruntime pins). The inference graph is
re-implemented in `gigaam_transcriber/gigaam_vad.py` and reproduces the upstream
probabilities to the last float32 bit (max |Δp| ≤ 4·10⁻⁷; the exact value depends on
the torch build and the thread count); the speech intervals are identical for all six
threshold settings of `tools/gigaam_vad_parity.py`.

Regenerate / verify:

```sh
curl -o /tmp/vad.ckpt https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/vad.ckpt
python tools/gigaam_vad_pack.py /tmp/vad.ckpt gigaam_transcriber/_weights/gigaam_vad_v4.pt
python tools/gigaam_vad_parity.py <16k-mono.wav>   # needs `pip install gigaam`
```

`GIGAAM_VAD_CHECKPOINT=/path/to/file.pt` overrides the path (such files are not
hash-checked; log their sha256 yourself).
