"""DNFS on a two-class 20 Newsgroups text task (Basehock rows of Tables 2 and C.6).

The paper's Basehock data have 7862 TF-IDF features and 1992 documents
(Table H.10). The preprocessing that produced exactly these features is not
part of this repository. This script follows the original script: the
classes sci.space and rec.autos of 20 Newsgroups, TF-IDF with English stop
words and at most --max-features terms. Results are therefore close to, but
not the same experiment as, the Basehock numbers in the paper.

Example:
    python experiments/basehock.py --evaluate --output results/basehock
"""

from common import base_parser, run_selection, save_results, set_seed

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from dnfs import FeatureSelector
from dnfs.evaluation import svm_score, task_model_score

CLASSES = ["sci.space", "rec.autos"]
# Table E.8; the input size depends on the vocabulary.
SELECTOR_HIDDEN = [512, 256, 512]
TASK_HIDDEN = [128, 512, 256]


def main():
    parser = base_parser(__doc__.splitlines()[0], epochs=200, factor_loss=0.5, batch_size=64)
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--data-dir", default=None, help="scikit-learn data cache")
    args = parser.parse_args()
    set_seed(args.seed)

    news = fetch_20newsgroups(subset="all", categories=CLASSES, data_home=args.data_dir)
    tfidf = TfidfVectorizer(stop_words="english", max_features=args.max_features)
    X = tfidf.fit_transform(news.data)
    labels = news.target
    terms = tfidf.get_feature_names_out()

    X_train, X_val, l_train, l_val = train_test_split(X, labels, test_size=0.2,
                                                      random_state=42)
    X_train = X_train.toarray().astype(np.float32)
    X_val = X_val.toarray().astype(np.float32)
    y_train, y_val = to_categorical(l_train, 2), to_categorical(l_val, 2)
    n = X_train.shape[1]
    print(f"{X.shape[0]} documents, {n} TF-IDF features")

    task_nodes = [n] + TASK_HIDDEN + [2]
    selector = FeatureSelector(selector_nodes=[n] + SELECTOR_HIDDEN + [n],
                               task_nodes=task_nodes, task_activation="softmax")
    history, selected = run_selection(selector, args, X_train, y_train, X_val, y_val,
                                      regression=False)
    words = [str(terms[i]) for i in selected]
    print(f"Selected {len(selected)} of {n} terms: {words}")
    summary = {"args": vars(args), "selected": selected.tolist(), "terms": words,
               "n_selected": len(selected)}

    if args.evaluate and len(selected) > 0:
        for name, features in [("all", None), ("selected", selected)]:
            summary[f"task_model_accuracy_{name}"] = task_model_score(
                task_nodes, X_train, y_train, X_val, y_val, features,
                task_activation="softmax", regression=False,
                epochs=args.eval_epochs, batch_size=args.batch_size)
            summary[f"svm_accuracy_{name}"] = svm_score(X_train, l_train, X_val, l_val,
                                                        features, regression=False)
        print({k: v for k, v in summary.items() if "accuracy" in k})

    save_results(args.output, history, summary)


if __name__ == "__main__":
    main()
