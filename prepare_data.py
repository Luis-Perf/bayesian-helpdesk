import pandas as pd

RAW_PATH = "data/raw/Dataset-pt.csv"          
OUT_PATH = "data/processed/tickets_pt_clean.csv"

def main():
    # Carrega o csv bruto
    df = pd.read_csv(RAW_PATH)
    print("Shape original:", df.shape)

    # Subject e body sem NaN
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")

    # Coluna de texto única: subject + body
    df["text"] = (df["subject"] + " " + df["body"]).str.strip()

    # Remove linhas sem categoria ou prioridade
    df = df.dropna(subset=["queue", "priority"])

    # Remove duplicados 
    df = df.drop_duplicates(subset=["text", "queue", "priority"])

    # Separa as colunas que vão ser usadas
    df_out = df[["text", "queue", "priority"]].copy()

    print("Shape após limpeza:", df_out.shape)
    print("\nAmostras de saída:")
    print(df_out.head().T)

    # Salva dataset processado
    df_out.to_csv(OUT_PATH, index=False)
    print(f"\nArquivo salvo em: {OUT_PATH}")

if __name__ == "__main__":
    main()
