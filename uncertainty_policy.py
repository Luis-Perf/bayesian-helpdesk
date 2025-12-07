import numpy as np
from typing import Dict, Any, Optional

# Thresholds padrão (podemos ajustar depois se quisermos)
DEFAULT_THRESHOLDS = {
    "conf_low": 0.10,   # abaixo disso é confiança muito baixa
    "conf_high": 0.30,  # acima disso consideramos alta confiança
    "gap_review": 0.02, # gap pequeno = modelo muito em dúvida
}


def classify_uncertainty(
    probs: np.ndarray,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Recebe o vetor de probabilidades de UM ticket (probs)
    e devolve informações sobre incerteza, incluindo status e se precisa revisão.

    probs: array 1D com as probabilidades por classe, ex: [0.1, 0.3, 0.6, ...]
    thresholds: dicionário opcional para ajustar limiares.
    """

    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    # Garante que é um array 1D
    probs = np.asarray(probs).flatten()
    if probs.ndim != 1:
        raise ValueError("probs deve ser um array 1D (probabilidades de um único exemplo).")

    # Ordena as probabilidades em ordem decrescente
    sorted_probs = np.sort(probs)[::-1]

    max_proba = float(sorted_probs[0])
    if len(sorted_probs) > 1:
        gap = float(sorted_probs[0] - sorted_probs[1])
    else:
        # Caso extremo: só 1 classe possível
        gap = 0.0

    conf_low = thresholds["conf_low"]
    conf_high = thresholds["conf_high"]
    gap_review = thresholds["gap_review"]

    # Lógica de decisão:
        # 1) Revisão obrigatória: confiança MUITO baixa OU gap muito pequeno
    if (max_proba < conf_low) or (gap < gap_review):
        status = "uncertain_review"
        needs_review = True

    # 2) Confiança baixa/média: entre conf_low e conf_high, com gap ok
    elif conf_low <= max_proba < conf_high:
        status = "low_confidence_auto"
        needs_review = False

    # 3) Confiança alta: acima de conf_high
    else:
        status = "high_confidence_auto"
        needs_review = False

    return {
        "max_proba": max_proba,
        "gap": gap,
        "status": status,
        "needs_review": needs_review,
        "thresholds": thresholds,
    }
