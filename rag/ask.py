"""Ask from the terminal:  python -m rag.ask "How volatile is TCS?" --symbol TCS.NS"""
import argparse

from .analyst import answer_question

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--symbol")
    a = ap.parse_args()
    r = answer_question(a.question, a.symbol)
    print(r["answer"], "\n")
    print("Sources:", *r["sources"], sep="\n  ")
