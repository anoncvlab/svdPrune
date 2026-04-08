import torch

def prune_vision_tokens(features, target_tokens=64, epsilon=0.8, min_tokens=4, return_indices=False):
    """
    Prune vision tokens using SVD-based leverage scores to retain essential variance.
    Adapted from activation map compression idea via tensor decomposition.
    
    Args:
        features: [num_tokens, hidden_size] tensor
        target_tokens: Target number of tokens to keep (if specified, overrides epsilon)
        epsilon: Variance threshold for epsilon-based pruning
        min_tokens: Minimum tokens to preserve
        return_indices: If True, return (pruned_features, keep_indices)
        
    
    Returns:
        pruned_features: Pruned token tensor
        keep_indices: (only if return_indices=True) indices of kept tokens
    """
    
    # If target_tokens is specified, use it directly
    if target_tokens is not None and features.shape[0] > target_tokens:
        device = features.device
        dtype = features.dtype
        features_float = features.float()

        U, S, Vh = torch.linalg.svd(features_float, full_matrices=False)

        var = S ** 2
        total_var = var.sum()
        cum_var = torch.cumsum(var, 0) / total_var
        k = min((cum_var >= 0.99).nonzero(as_tuple=True)[0][0].item() + 1 if (cum_var >= 0.99).any() else features.shape[1], features.shape[1])

        U_trunc = U[:, :k]
        leverages = torch.sum(U_trunc ** 2, dim=1) / k

        # Select top target_tokens based on leverage scores
        sorted_lev, indices = torch.sort(leverages, descending=True)
        m = min(target_tokens, features.shape[0])

        keep_indices = indices[:m]
        keep_indices = torch.sort(keep_indices)[0]  # Maintain relative order

        print(f"[SVD PRUNING] Reducing vision tokens: {features.shape[0]} → {m} tokens (keeping top-{m} by leverage score)")

        pruned_features = features[keep_indices]
        if return_indices:
            return pruned_features, keep_indices
        return pruned_features
    
    # Original epsilon-based pruning
    if features.shape[0] <= min_tokens:
        print(f"[SVD PRUNING] Skipping pruning: {features.shape[0]} tokens <= min_tokens={min_tokens}")
        if return_indices:
            return features, torch.arange(features.shape[0], device=features.device)
        return features

    device = features.device
    dtype = features.dtype
    features_float = features.float()

    U, S, Vh = torch.linalg.svd(features_float, full_matrices=False)

    var = S ** 2
    total_var = var.sum()
    cum_var = torch.cumsum(var, 0) / total_var
    k = (cum_var >= epsilon).nonzero(as_tuple=True)[0][0].item() + 1

    U_trunc = U[:, :k]
    leverages = torch.sum(U_trunc ** 2, dim=1) / k  # Normalized so sum(leverages) = 1

    sorted_lev, indices = torch.sort(leverages, descending=True)
    cum_lev = torch.cumsum(sorted_lev, dim=0)
    m = (cum_lev >= epsilon).nonzero(as_tuple=True)[0][0].item() + 1
    m = max(m, min_tokens)

    keep_indices = indices[:m]
    keep_indices = torch.sort(keep_indices)[0]  # Maintain relative order

    print(f"[SVD PRUNING] Epsilon-based pruning: {features.shape[0]} → {m} tokens (epsilon={epsilon}, k={k})")

    pruned_features = features[keep_indices]

    if return_indices:
        return pruned_features, keep_indices
    return pruned_features
