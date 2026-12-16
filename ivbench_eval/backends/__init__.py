"""External-model adapters (OCR, VLM, subject detector, pose, identity).

Each backend is a narrow interface with a real implementation (guarded imports)
and a deterministic fake for offline tests. The metric core never imports a
model directly — only these protocols.
"""
