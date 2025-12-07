from typing import Dict, Any

import numpy as np
from joblib import load

from uncertainty_policy import classify_uncertainty

CATEGORY_MODEL_PATH = "models/category_nb.joblib"
PRIORITY_MODEL_PATH = "models/priority_nb.joblib"

# Carrega os modelos treinados
category_model = load(CATEGORY_MODEL_PATH)
priority_model = load(PRIORITY_MODEL_PATH)


def predict_ticket(text: str) -> Dict[str, Any]:
    """
    Dado o texto completo de um ticket (assunto + corpo),
    retorna categoria, prioridade e informações de incerteza da categoria.
    """
    if not text or not text.strip():
        raise ValueError("O texto do ticket não pode ser vazio.")

    texts = [text]

    # ----- Categoria -----
    cat_proba = category_model.predict_proba(texts)[0]  # vetor 1D
    cat_pred = category_model.predict(texts)[0]

    unc_info = classify_uncertainty(np.array(cat_proba))

    # ----- Prioridade -----
    pri_proba = priority_model.predict_proba(texts)[0]
    pri_pred = priority_model.predict(texts)[0]

    return {
        "input_text": text,
        "category": {
            "label": cat_pred,
            "proba": cat_proba.tolist(),
            "uncertainty": unc_info,
        },
        "priority": {
            "label": pri_pred,
            "proba": pri_proba.tolist(),
        },
    }

if __name__ == "__main__":
    print("Digite um texto de ticket (em português).")
    print("Digite 'sair' para encerrar.\n")

    while True:
        try:
            user_text = input("Ticket> ")
        except EOFError:
            # Caso raro (EOF no input), só encerra com uma mensagem
            print("\nEOF recebido, encerrando.")
            break

        user_text = user_text.strip()

        if not user_text:
            print("Linha vazia. Digite um texto ou 'sair' para encerrar.\n")
            continue

        if user_text.lower() in {"sair", "exit", "quit"}:
            break

        result = predict_ticket(user_text)

        print("\n=== Predição ===")
        print(f"Categoria: {result['category']['label']}")
        print(f"Prioridade: {result['priority']['label']}")

        unc = result["category"]["uncertainty"]
        print("\n--- Incerteza (categoria) ---")
        print(f"max_proba   : {unc['max_proba']:.3f}")
        print(f"gap         : {unc['gap']:.3f}")
        print(f"status      : {unc['status']}")
        print(f"needs_review: {unc['needs_review']}")
        print("=" * 60 + "\n")
