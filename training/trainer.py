# Adapted from MinkLoc3Dv2: https://github.com/jac99/MinkLoc3Dv2
import torch


def tensors_to_numbers(stats):
    return {k: v.item() if torch.is_tensor(v) else v for k, v in stats.items()}


def print_stats(phase, stats):
    s = f"{phase}  loss: {stats['loss']:.4f}   embedding norm: {stats['avg_embedding_norm']:.3f}  "
    if 'positives_per_query' in stats:
        s += f"#positives per query: {stats['positives_per_query']:.1f}   "
    if 'best_positive_ranking' in stats:
        s += f"best positive rank: {stats['best_positive_ranking']:.1f}   "
    if 'recall' in stats:
        s += f"Recall@1: {stats['recall'][1]:.4f}   "
    if 'ap' in stats:
        s += f"AP: {stats['ap']:.4f}   "
    print(s, flush=True)


def multistaged_training_step(batch, positives_mask, negatives_mask, model, phase, device, optimizer, loss_fn):
    """Multi-staged backpropagation, as in "Learning with Average Precision: Training Image Retrieval
    with a Listwise Loss" (Revaud et al.): the full batch (2048 elements) is embedded in chunks without
    gradients, the loss gradient w.r.t. the embeddings is computed on the whole batch, and the chunks are
    re-embedded with gradients to back-propagate it. `batch` is a list of (chunk, C, H, W) tensors.
    """
    assert phase in ['train', 'val']
    model.train(phase == 'train')

    # Stage 1 - embed every chunk without gradients (BatchNorm statistics are updated in train mode)
    with torch.no_grad():
        embeddings = torch.cat([model(chunk.to(device, non_blocking=True)) for chunk in batch], dim=0)
    torch.cuda.empty_cache()

    # Stage 2 - gradient of the loss w.r.t. the embeddings
    with torch.set_grad_enabled(phase == 'train'):
        if phase == 'train':
            embeddings.requires_grad_(True)
        loss, stats = loss_fn(embeddings, positives_mask, negatives_mask)
        stats = tensors_to_numbers(stats)
        if phase == 'train':
            loss.backward()
            embeddings_grad = embeddings.grad
    embeddings, loss = None, None

    # Stage 3 - re-embed with gradients and chain the cached embedding gradients into the weights
    if phase == 'train':
        optimizer.zero_grad()
        i = 0
        for chunk in batch:
            out = model(chunk.to(device, non_blocking=True))
            out.backward(gradient=embeddings_grad[i: i + len(out)])
            i += len(out)
        optimizer.step()

    torch.cuda.empty_cache()
    return stats
