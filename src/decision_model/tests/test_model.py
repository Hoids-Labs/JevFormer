import torch
from transformers import T5Config, T5EncoderModel

from decision_model.data import IGNORE_INDEX
from decision_model.masking import sample_mask
from decision_model.model import ParallelDecisionModel, token_cross_entropy

VOCAB = 100
D = 32
L = 12
IN = 768


def tiny_model(num_prefix: int = 1, latent_dim: int = 0) -> ParallelDecisionModel:
    torch.manual_seed(0)
    cfg = T5Config(
        vocab_size=VOCAB,
        d_model=D,
        d_kv=8,
        d_ff=64,
        num_layers=2,
        num_heads=4,
        dropout_rate=0.0,
    )
    return ParallelDecisionModel(
        T5EncoderModel(cfg),
        num_positions=L,
        num_prefix=num_prefix,
        latent_dim=latent_dim,
        in_dim=IN,
    )


def test_output_shape_is_one_pass_over_all_positions():
    for num_prefix in (1, 2):
        model = tiny_model(num_prefix=num_prefix).eval()
        logits = model(torch.randn(3, IN))
        assert logits.shape == (3, L, VOCAB)


def test_last_decision_position_influences_first_output():
    # Key check for the encoder-stack design. A causal decoder would give exactly zero here.
    model = tiny_model().eval()
    logits = model(torch.randn(2, IN))
    logits[:, 0].sum().backward()
    grad = model.decisions.tokens.grad
    assert grad is not None
    assert grad[-1].abs().sum() > 0


def test_loss_backpropagates_to_conditioner():
    model = tiny_model().train()
    labels = torch.randint(0, VOCAB, (2, L))
    loss = token_cross_entropy(model(torch.randn(2, IN)), labels)
    loss.backward()
    assert model.conditioner.proj.weight.grad.abs().sum() > 0


def test_output_depends_on_embedding():
    model = tiny_model().eval()
    a = model(torch.randn(1, IN))
    b = model(torch.randn(1, IN))
    assert not torch.allclose(a, b)


def test_eval_is_deterministic():
    model = tiny_model().eval()
    emb = torch.randn(2, IN)
    assert torch.equal(model(emb), model(emb))


def test_vocab_head_starts_from_input_embeddings():
    model = tiny_model()
    assert torch.equal(
        model.vocab_head.weight, model.encoder.get_input_embeddings().weight
    )


def test_padded_positions_do_not_contribute_to_loss():
    model = tiny_model().eval()
    logits = model(torch.randn(2, IN))
    labels = torch.randint(0, VOCAB, (2, L))
    labels[:, -4:] = IGNORE_INDEX  # simulate padding

    base = token_cross_entropy(logits, labels)
    noisy = logits.clone()
    noisy[:, -4:] += 100.0 * torch.randn_like(noisy[:, -4:])
    assert torch.allclose(base, token_cross_entropy(noisy, labels))


def test_label_length_mismatch_raises():
    logits = torch.zeros(2, L, VOCAB)
    labels = torch.zeros(2, L - 1, dtype=torch.long)
    try:
        token_cross_entropy(logits, labels)
    except ValueError as e:
        assert "do not match" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_shared_latent_is_per_sample_and_deterministic_in_eval():
    model = tiny_model(latent_dim=4).eval()
    emb = torch.randn(1, IN)
    z1, z2 = torch.randn(1, 4), torch.randn(1, 4)
    a = model(emb, latent=z1)
    assert torch.equal(model(emb, latent=z1), a)
    assert not torch.allclose(a, model(emb, latent=z2))


def test_hidden_position_cannot_see_its_own_target():
    model = tiny_model().eval()
    emb = torch.randn(2, IN)
    labels = torch.randint(1, VOCAB, (2, L))
    masked = sample_mask(labels, 0.5)

    a = model(emb, target_ids=labels, masked=masked)
    changed = labels.clone()
    changed[masked] = (changed[masked] + 1) % VOCAB  # alter only the hidden answers
    b = model(emb, target_ids=changed, masked=masked)
    assert torch.equal(a[masked], b[masked])


def test_visible_tokens_influence_hidden_predictions():
    model = tiny_model().eval()
    emb = torch.randn(1, IN)
    labels = torch.randint(1, VOCAB, (1, L))
    masked = torch.zeros(1, L, dtype=torch.bool)
    masked[0, 0] = True  # only position 0 is hidden; everything else is visible

    a = model(emb, target_ids=labels, masked=masked)
    changed = labels.clone()
    changed[0, -1] = (changed[0, -1] + 1) % VOCAB  # alter a visible token
    b = model(emb, target_ids=changed, masked=masked)
    assert not torch.allclose(a[0, 0], b[0, 0])
