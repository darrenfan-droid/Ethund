"""
Signature Features for Crypto Options Path Analysis
=====================================================
Model-free path feature extraction using iterated integrals.

For a path X: [0,T] → R^d, the signature S(X) up to level N is the collection 
of all iterated integrals. Signatures encode the geometric properties of paths
(drift, volatility, skew, kurtosis, lead-lag effects) WITHOUT model assumptions.

Uses for our trading:
  1. Trade filtering: given 50 OTM options, pick top 5 based on path signature similarity
  2. Exit timing: signature features as input to RL state
  3. Regime detection: cluster path signatures to identify market regimes
  4. Option quality scoring: how "similar" is current path to historically profitable paths?

Pure numpy implementation (no esig dependency) for levels 1-3.
"""

import numpy as np
from typing import Tuple, List, Optional


def compute_signature(path_2d: np.ndarray, level: int = 3) -> np.ndarray:
    """
    Compute truncated signature of a 2D path.
    
    For a path with coordinates (x_t, y_t) where:
      - x_t = normalized time or log-price
      - y_t = volatility proxy or volume
    
    Level 1: [∫dx, ∫dy]  (2 features)
    Level 2: [∫∫dxdx, ∫∫dxdy, ∫∫dydx, ∫∫dydy]  (4 features)  
    Level 3: 8 features via Chen's identity
    Total: 2 + 4 + 8 = 14 features for level 3
    
    Args:
        path_2d: (n_steps, 2) array of path coordinates
        level: Truncation level (1-4)
    
    Returns:
        Signature terms as flat array
    """
    n = len(path_2d) - 1
    if n < 1:
        return np.array([])
    
    # Increments
    dx = np.diff(path_2d[:, 0])
    dy = np.diff(path_2d[:, 1])
    
    # Level 1: path increments
    S1_x = np.sum(dx)
    S1_y = np.sum(dy)
    
    features = [S1_x, S1_y]
    
    if level >= 2:
        # Level 2: double integrals
        # S^{i,j} = ∫_0^T ∫_0^t dX^i_s dX^j_t
        # For discrete path: S^{i,j} = Σ_{k<l} dX^i_k dX^j_l + ½ Σ_k dX^i_k dX^j_k
        
        Sig_xx = 0.0; Sig_xy = 0.0; Sig_yx = 0.0; Sig_yy = 0.0
        
        for k in range(n):
            for l in range(k+1, n):
                Sig_xx += dx[k] * dx[l]
                Sig_xy += dx[k] * dy[l]
                Sig_yx += dy[k] * dx[l]
                Sig_yy += dy[k] * dy[l]
        
        # Add the diagonal (½ correction for Ito)
        Sig_xx += 0.5 * np.sum(dx**2)
        Sig_xy += 0.5 * np.sum(dx * dy)
        Sig_yx += 0.5 * np.sum(dy * dx)
        Sig_yy += 0.5 * np.sum(dy**2)
        
        features.extend([Sig_xx, Sig_xy, Sig_yx, Sig_yy])
    
    if level >= 3:
        # Level 3: triple integrals
        # S^{i,j,k} = ∫∫∫ dX^i dX^j dX^k (with ordering i,j,k)
        # 2^3 = 8 terms for 2D path
        
        triples = np.zeros(8)
        # Indices: (0,0,0), (0,0,1), (0,1,0), (0,1,1), (1,0,0), (1,0,1), (1,1,0), (1,1,1)
        increments = np.column_stack([dx, dy])  # (n, 2)
        
        for k in range(n):
            for l in range(k+1, n):
                for m in range(l+1, n):
                    # Triple product
                    triples[0] += dx[k] * dx[l] * dx[m]
                    triples[1] += dx[k] * dx[l] * dy[m]
                    triples[2] += dx[k] * dy[l] * dx[m]
                    triples[3] += dx[k] * dy[l] * dy[m]
                    triples[4] += dy[k] * dx[l] * dx[m]
                    triples[5] += dy[k] * dx[l] * dy[m]
                    triples[6] += dy[k] * dy[l] * dx[m]
                    triples[7] += dy[k] * dy[l] * dy[m]
        
        features.extend(triples.tolist())
    
    return np.array(features)


def compute_log_signature(path_2d: np.ndarray, level: int = 3) -> np.ndarray:
    """
    Compute log-signature (more compact representation).
    For 2D path level 3: [S1_x, S1_y, S{xy}-S{yx}, S{xxy}-S{xyx}+S{yxx} if level≥3]
    
    The log-signature removes redundant information from the signature
    (nonlinear constraints from shuffle identity), giving the minimal
    set of linearly independent features.
    """
    sig = compute_signature(path_2d, level)
    
    if level == 1:
        return sig  # Same as signature at level 1
    
    S1_x, S1_y = sig[0], sig[1]
    Sig_xx, Sig_xy, Sig_yx, Sig_yy = sig[2], sig[3], sig[4], sig[5]
    
    # Lie bracket = Sig_xy - Sig_yx (the "area" of the path)
    area = Sig_xy - Sig_yx  # This is the key feature: path roughness / mean reversion
    
    logsig = [S1_x, S1_y, area]
    
    if level >= 3:
        triples = sig[6:14]
        # Level 3 log terms (simplified for 2D)
        # Main independent terms
        logsig.append(triples[1] - triples[4])  # Hall basis term
        logsig.append(triples[2] - triples[5])  # Hall basis term
    
    return np.array(logsig)


def extract_path_features(price_path: np.ndarray, vol_path: Optional[np.ndarray] = None,
                          level: int = 3) -> np.ndarray:
    """
    Extract signature-based features from a price path.
    
    Args:
        price_path: 1D array of prices over time
        vol_path: Optional 1D array of volatility/volume
        level: Signature truncation level
        
    Returns:
        Feature vector combining signatures + statistical features
    """
    n = len(price_path)
    
    # Time coordinate (normalized)
    time = np.linspace(0, 1, n)
    
    # Log-price (better behaved for signatures)
    log_price = np.log(np.maximum(price_path, 1e-6))
    log_price_norm = (log_price - log_price[0]) / (np.std(log_price) + 1e-8)
    
    if vol_path is not None:
        vol_norm = (vol_path - vol_path[0]) / (np.std(vol_path) + 1e-8)
        path_2d = np.column_stack([log_price_norm, vol_norm])
    else:
        # Use time as second coordinate
        path_2d = np.column_stack([log_price_norm, time])
    
    # Compute log-signature
    logsig = compute_log_signature(path_2d, level)
    
    # Add traditional statistical features
    returns = np.diff(log_price)
    stats = np.array([
        np.mean(returns) * 100,         # drift (bps)
        np.std(returns) * np.sqrt(365.25*24) * 100,  # annualized vol (%)
        float(np.mean(returns**3) / (np.std(returns)**3 + 1e-8)),  # skewness
        float(np.mean(returns**4) / (np.std(returns)**4 + 1e-8) - 3),  # excess kurtosis
        np.max(np.abs(returns)) / (np.std(returns) + 1e-8),  # max drawdown/return ratio
        float(np.sum(returns**2) / n),  # realized variance
    ])
    
    return np.concatenate([logsig, stats])


def batch_extract_features(paths: np.ndarray, level: int = 3) -> np.ndarray:
    """
    Extract features from multiple paths.
    
    Args:
        paths: (n_paths, n_steps) array of price paths
        level: Signature truncation level
        
    Returns:
        (n_paths, n_features) feature matrix
    """
    n_paths = paths.shape[0]
    features_list = []
    
    for p in range(n_paths):
        feats = extract_path_features(paths[p], level=level)
        features_list.append(feats)
    
    return np.array(features_list)


def score_option_trade(path_segment: np.ndarray, profitable_templates: np.ndarray) -> float:
    """
    Score how similar a current path segment is to historically profitable paths.
    
    Args:
        path_segment: Current price path segment
        profitable_templates: (n_templates, n_features) features from profitable trades
        
    Returns:
        Similarity score (0-1, higher = more similar to profitable patterns)
    """
    current_feats = extract_path_features(path_segment, level=3)
    
    # Cosine similarity to each template
    similarities = []
    for template in profitable_templates:
        dot = np.dot(current_feats, template)
        norm = np.linalg.norm(current_feats) * np.linalg.norm(template)
        sim = dot / (norm + 1e-10)
        similarities.append(max(sim, 0))
    
    return float(np.mean(similarities)) if similarities else 0.5


class SignatureTradeFilter:
    """
    Use signature features to filter option trades before running full pricing models.
    
    Steps:
      1. Compute signatures of recent price path
      2. Compare to database of "profitable" and "unprofitable" path signatures
      3. Score each candidate option
      4. Filter out low-scoring options (save compute time)
    """
    
    def __init__(self):
        self.profitable_signatures: List[np.ndarray] = []
        self.unprofitable_signatures: List[np.ndarray] = []
    
    def add_trade_result(self, path: np.ndarray, was_profitable: bool):
        """Record a trade outcome to build the signature database."""
        feats = extract_path_features(path, level=3)
        if was_profitable:
            self.profitable_signatures.append(feats)
        else:
            self.unprofitable_signatures.append(feats)
    
    def filter_candidates(self, current_path: np.ndarray, 
                         candidates: List[dict]) -> List[Tuple[dict, float]]:
        """
        Score and rank option candidates.
        
        Args:
            current_path: Recent price path (e.g., last 4h)
            candidates: List of {'name': ..., 'K': ..., 'ask': ..., 'type': ...}
            
        Returns:
            List of (candidate, score) sorted by score descending
        """
        if not self.profitable_signatures:
            return [(c, 0.5) for c in candidates]  # No history, neutral score
        
        current_feats = extract_path_features(current_path, level=3)
        
        scored = []
        for cand in candidates:
            # Compute similarity to profitable vs unprofitable templates
            profit_sims = []
            for pf in self.profitable_signatures[:100]:  # Limit for speed
                dot = np.dot(current_feats, pf)
                norm = np.linalg.norm(current_feats) * np.linalg.norm(pf) + 1e-10
                profit_sims.append(max(dot / norm, 0))
            
            unprofit_sims = []
            for uf in self.unprofitable_signatures[:100]:
                dot = np.dot(current_feats, uf)
                norm = np.linalg.norm(current_feats) * np.linalg.norm(uf) + 1e-10
                unprofit_sims.append(max(dot / norm, 0))
            
            profit_score = np.mean(profit_sims) if profit_sims else 0
            unprofit_score = np.mean(unprofit_sims) if unprofit_sims else 0
            
            # Score: high if more like profitable, less like unprofitable
            score = (profit_score - unprofit_score + 1) / 2  # Normalize to [0,1]
            scored.append((cand, score))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored
