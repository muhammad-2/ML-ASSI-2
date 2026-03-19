# ═══════════════════════════════════════════════════════════════════════════════
# TASK 6: Explainability and Robotics Suitability
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("TASK 6: Explainability and Robotics Suitability")
print("=" * 60)
 
# ── 6a: LSTM Temporal Sensitivity (gradient-based saliency) ──────────────────
print("\n[6a] Analyzing LSTM temporal sensitivity...")
lstm_model.train()   # Enable gradients
sample_x, sample_y = next(iter(val_loader))
sample_x = sample_x[:1].to(device).requires_grad_(True)
output    = lstm_model(sample_x)
output[0, output[0].argmax()].backward()
 
saliency = sample_x.grad.abs().mean(dim=-1).squeeze().cpu().detach().numpy()
 
fig, ax = plt.subplots(figsize=(10, 3))
ax.fill_between(range(len(saliency)), saliency, alpha=0.7, color='steelblue')
ax.set_title('LSTM Temporal Sensitivity (Gradient Saliency)')
ax.set_xlabel('Time Step'); ax.set_ylabel('Gradient Magnitude')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('task6_lstm_saliency.png', dpi=150)
plt.show()
 
# ── 6b: Transformer Attention Weights ────────────────────────────────────────
print("\n[6b] Visualizing Transformer attention weights...")
 
# Hook to capture attention weights from the first transformer layer
attention_weights = {}
 
def attention_hook(module, input, output):
    # TransformerEncoderLayer stores attn_output_weights when need_weights=True
    # We approximate by using the output and computing self-similarity
    pass
 
trans_model.eval()
sample_x_t = sample_x.detach().requires_grad_(False)
with torch.no_grad():
    proj  = trans_model.input_proj(sample_x_t)
    proj  = trans_model.pos_enc(proj)
    out   = trans_model.transformer.layers[0].self_attn(
        proj, proj, proj, need_weights=True
    )
    attn  = out[1].squeeze(0).cpu().numpy()   # (seq_len, seq_len)
 
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(attn[:50, :50], cmap='viridis', aspect='auto')
plt.colorbar(im, ax=ax, label='Attention Weight')
ax.set_title('Transformer Attention Map (First 50 Time Steps)')
ax.set_xlabel('Key Position'); ax.set_ylabel('Query Position')
plt.tight_layout()
plt.savefig('task6_attention_map.png', dpi=150)
plt.show()
print("Plot saved: task6_attention_map.png")
 
# ── 6c: Print Robotics Suitability Discussion ─────────────────────────────────
print("""
ROBOTICS SUITABILITY DISCUSSION
─────────────────────────────────
Metric            │ LSTM                     │ Transformer
──────────────────┼──────────────────────────┼──────────────────────────
Latency           │ Low (sequential, fast)   │ Higher (attention is O(n²))
Interpretability  │ Moderate (saliency maps) │ High (attention weights)
Real-time use     │ Suitable                 │ Needs optimization (quantize)
Long dependencies │ Limited (vanishing grad) │ Excellent (global attention)
Parameter count   │ Lower                    │ Higher (needs more data)
 
Conclusion:
  LSTM is better suited for real-time, low-latency robotics control.
  Transformer excels when long-range temporal patterns matter and
  interpretability is required (e.g., clinical BCI systems).
""")