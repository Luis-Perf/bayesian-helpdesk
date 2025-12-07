# Bayesian Helpdesk 🇧🇷

Projeto em Python para **classificar automaticamente tickets de helpdesk**, usando **Naive Bayes** e **TF‑IDF**.  
Para cada ticket de texto, o sistema prevê:

- **Categoria (queue)** – ex.: `IT & Technology/Hardware Support`, `Pets & Animals/Pet Services`, `Food & Drink/Groceries` etc.
- **Prioridade (priority)** – `very_low`, `low`, `medium`, `high`, `critical`
- Um rótulo simples de **confiança/incaerteza** para a categoria, baseado nas probabilidades do modelo (Bayes).

O foco desta primeira versão é o **pipeline local em Python**, bem organizado para servir como base para uma futura API e deploy em nuvem.

---

## Estrutura do projeto

```text
bayesian-helpdesk/
  data/
    raw/                  # CSVs brutos (ex.: tickets_pt.csv filtrado para PT-BR)
    processed/            # CSVs limpos/prontos para treino (tickets_pt_clean.csv)
  models/
    category_nb.joblib    # modelo treinado para categoria (Naive Bayes)
    priority_nb.joblib    # modelo treinado para prioridade
  inference.py            # função de inferência + CLI para testes manuais
  prepare_data.py         # prepara o dataset processado a partir do bruto
  train_models.py         # treina e salva os modelos em /models
  uncertainty_policy.py   # regra de tratamento de incerteza da categoria
  requirements.txt
  README.md
```

---

## Como rodar localmente

### 1. Ambiente virtual e dependências

```bash
python -m venv .venv
# PowerShell:
.\.venv\Scripts\Activate.ps1
# ou CMD:
.\.venv\Scriptsctivate

pip install -r requirements.txt
```

### 2. Preparar os dados

Coloque o CSV filtrado para PT-BR em `data/raw/tickets_pt.csv` e rode:

```bash
python prepare_data.py
```

Isso gera `data/processed/tickets_pt_clean.csv` com as colunas:
- `text`  → assunto + corpo concatenados
- `queue` → categoria (fila)
- `priority` → prioridade

### 3. Treinar os modelos

```bash
python train_models.py
```

O script:
- lê `data/processed/tickets_pt_clean.csv`,
- faz o split treino/teste,
- treina dois modelos Naive Bayes (categoria e prioridade),
- imprime métricas de acurácia e classification report,
- salva os modelos em `models/category_nb.joblib` e `models/priority_nb.joblib`.

### 4. Testar a inferência via CLI

```bash
python inference.py
```

Exemplo de uso:

```text
Digite um texto de ticket (em português).
Digite 'sair' para encerrar.

Ticket> Meu cachorro está doente, peço para tentar agendar uma consulta

=== Predição ===
Categoria: Pets & Animals/Pet Services
Prioridade: medium

--- Incerteza (categoria) ---
max_proba   : 0.112
gap         : 0.049
status      : low_confidence_auto
needs_review: False
============================================================
```

---

## Tratamento de incerteza (resumo)

A incerteza é calculada em cima das probabilidades do Naive Bayes (`predict_proba`) para a **categoria**:

- `max_proba` → maior probabilidade entre todas as classes,
- `gap` → diferença entre a 1ª e a 2ª maiores probabilidades.

Com base nesses valores, a função `classify_uncertainty` (em `uncertainty_policy.py`) rotula cada ticket em três níveis:

- `high_confidence_auto` → modelo muito seguro, pode rotear automaticamente;
- `low_confidence_auto` → modelo decide, mas marca como baixa confiança;
- `uncertain_review` → modelo realmente em dúvida; idealmente revisado por um analista humano.

Esses limiares são configuráveis e foram calibrados a partir da análise das distribuições de `max_proba`, `gap` e acurácia em faixas de confiança no conjunto de teste.

---

## Próximos passos

### 1. API REST com FastAPI

- Criar um arquivo `api.py` com uma aplicação FastAPI.
- Endpoint `POST /predict` recebendo um JSON simples:

  ```json
  { "text": "texto do ticket em português" }
  ```

- Resposta JSON contendo:

  ```json
  {
    "category": {
      "label": "...",
      "uncertainty": {
        "max_proba": 0.42,
        "gap": 0.18,
        "status": "high_confidence_auto",
        "needs_review": false
      }
    },
    "priority": {
      "label": "high"
    }
  }
  ```

### 2. Deploy em AWS (Fase 2)

- Empacotar a API + modelos para rodar em uma instância **EC2** simples.
- Configurar logs e variáveis de ambiente.
- Documentar no README como subir a aplicação na nuvem.

### 3. Melhorias futuras de modelo

- Ajustes finos nos thresholds de incerteza (`uncertainty_policy.py`).
- Testar outros algoritmos de classificação de texto (Logistic Regression, Linear SVM).
- Explorar embeddings mais robustos para frases curtas.

---

## Autor

Projeto desenvolvido para estudo e portfólio em Machine Learning aplicado a Helpdesk/Service Desk.

Sinta-se à vontade para abrir issues ou sugestões de melhoria. 🙂
