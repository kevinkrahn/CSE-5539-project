import torch
import torch.nn.functional as F
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def main():
    torch.manual_seed(123)
    tokens = torch.randint(0, 128, (2, 129), device="cuda")
    inputs, targets = tokens[:, :-1], tokens[:, 1:]

    for name, attention_layers in [
        ("mamba3", []),
        ("hybrid", [1]),
        ("transformer", [0, 1]),
    ]:
        config = MambaConfig(
            d_model=128,
            n_layer=2,
            vocab_size=128,
            d_intermediate=256,
            ssm_cfg={
                "layer": "Mamba3",
                "d_state": 128,
                "headdim": 64,
                "is_mimo": False,
            },
            attn_layer_idx=attention_layers,
            attn_cfg={"num_heads": 2, "causal": True, "rotary_emb_dim": 64},
            fused_add_norm=False,
        )
        model = MambaLMHeadModel(config, device="cuda").train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs).logits
            loss = F.cross_entropy(logits.reshape(-1, 128), targets.reshape(-1))

        assert torch.isfinite(loss), f"{name}: nonfinite loss"
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0, error_if_nonfinite=True
        )
        optimizer.step()
        print(f"{name}: loss={loss.item():.4f}, grad_norm={grad_norm.item():.4f}, update OK")
        del model, optimizer, logits, loss


if __name__ == "__main__":
    main()
