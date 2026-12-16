# Upstream provenance

- Repository: https://github.com/XYPB/MammoFlow
- Inspected revision: `54a41101d69628d93b686d4ddeac493f8089aaec`
- Paper: *MammoFlow: Multiview Mammogram Synthesis with Anatomically
  Consistent Flow Matching*, MICCAI 2026, arXiv:2606.28537
- Intended integration point: `train_sd35_lora_mv.py`, next to the existing
  `--compute_alignment_emd` loss path.
- Existing VinDr training entry point: `scripts/train_vindr.sh`
- Existing EMD implementation: `models/mammo_aligner.py`

Do not silently track upstream `main`: record the commit used for every
experiment so changes to preprocessing or loss scheduling remain auditable.

