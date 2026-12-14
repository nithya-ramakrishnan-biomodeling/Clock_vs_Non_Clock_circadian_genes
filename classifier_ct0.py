import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import seaborn as sns
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.model_selection import train_test_split, KFold, cross_val_score, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split


def plot_confusion_matrix(y_true, y_pred, classes, prefix="ct0_classifier"):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_norm = confusion_matrix(y_true, y_pred, labels=classes, normalize="true")

    print("\nConfusion Matrix (rows = true, cols = predicted):")
    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in classes],
        columns=[f"Pred_{c}" for c in classes],
    )
    print(cm_df.to_string())

    print("\nConfusion Matrix (normalised by true class):")
    print(pd.DataFrame(cm_norm, index=cm_df.index, columns=cm_df.columns).round(3).to_string())

    # If binary, also report TN / FP / FN / TP explicitly
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print(f"\nTN: {tn}  FP: {fp}  FN: {fn}  TP: {tp}")


    cm_df.to_csv(f"{prefix}_p_confusion_matrix.csv")


    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=axes[0], cmap="Blues", values_format="d", colorbar=False
    )
    axes[0].set_title("Confusion Matrix (counts)")

    ConfusionMatrixDisplay(cm_norm, display_labels=classes).plot(
        ax=axes[1], cmap="Blues", values_format=".2f", colorbar=False
    )
    axes[1].set_title("Confusion Matrix (normalised by true class)")

    plt.tight_layout()
    plt.savefig(f"{prefix}_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix saved: {prefix}_confusion_matrix.png / .csv")


def shap_explain(model, X_test, features):
    X_test = pd.DataFrame(X_test, columns=features)
    print("Rows used for SHAP:", len(X_test))

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    print("\n--- SHAP Values ---")
    print("SHAP array shape:", shap_values.values.shape)

    values = shap_values.values

    if values.ndim == 3:
        # Shape: (samples, features, classes) -> select class 1
        class1_shap = values[:, :, 1]
    elif values.ndim == 2:
        # Shape: (samples, features)
        class1_shap = values

    print("SHAP shape: ", class1_shap.shape)

    shap_values = shap.Explanation(
        values=class1_shap,
        data=X_test.values,
        feature_names=features
    )

    shap.plots.violin(shap_values, max_display=20, show=False)
    plt.savefig("ct0_classifier_violin.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Beeswarm plot
    shap.plots.beeswarm(shap_values, max_display=20, show=False)
    plt.savefig("ct0_classifier_shap.png", dpi=300, bbox_inches="tight")
    plt.close()

    # SHAP DataFrame
    shap_df = pd.DataFrame(
        class1_shap,
        columns=features,
        index=X_test.index
    )

    # Mean absolute SHAP importance
    mean_abs_shap = np.abs(class1_shap).mean(axis=0)

    shap_importance = pd.DataFrame({
        "Feature": features,
        "Mean_Absolute_SHAP": mean_abs_shap
    })

    shap_importance = shap_importance.sort_values(
        by="Mean_Absolute_SHAP",
        ascending=False
    )

    print("\nTop 20 SHAP features:")
    print(shap_importance.head(20).to_string(index=False))

    # Spearman correlation of top 20 SHAP features
    top20_features = shap_importance.head(20)["Feature"].tolist()

    top20_shap_df = shap_df[top20_features]

    spearman_corr = top20_shap_df.corr(method="spearman")

    print("\nSpearman correlation matrix of TOP 20 SHAP values:")
    print(spearman_corr.round(3))

    plt.figure(figsize=(18, 15))

    sns.heatmap(
        spearman_corr,
        cmap="coolwarm",
        vmin=-1.00,
        vmax=1.00,
        center=0,
        annot=True,
        fmt=".3f",
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Spearman correlation"}
    )

    plt.tick_params(axis="x", labelsize=14)
    plt.tick_params(axis="y", labelsize=14)

    plt.title("Spearman Correlation - Top 20 SHAP Features")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        "ct0_Top20_SHAP_Spearman_Correlation.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # Save feature importance
    shap_importance.to_csv(
        "ct0_SHAP_feature_importance.csv",
        index=False
    )

    print("\nSHAP plots and feature importance saved.")


if __name__ == "__main__":
    data = pd.read_csv(
        "/home/group_nithya01/shreya/ML_MODEL_LABELED_INPUT.csv",
            na_values=["NA", "null", "?", " "]
        )
    train_gene_names = pd.read_csv("/home/group_nithya01/shreya/train_genes1.csv")["name"]
    test_gene_names = pd.read_csv("/home/group_nithya01/shreya/test_genes1.csv")["name"]

    train_df = data[data["name"].isin(train_gene_names)].copy()
    test_df = data[data["name"].isin(test_gene_names)].copy()

    print("Number of genes in TRAIN set:", train_df["name"].nunique())
    print("Number of genes in TEST set:", test_df["name"].nunique())

    print("Number of genes in TRAIN set:", train_df["name"].nunique())
    print("Number of genes in TEST set:", test_df["name"].nunique())
    print(data.columns)

    train_df = data[data["name"].isin(train_gene_names)].copy()
    test_df = data[data["name"].isin(test_gene_names)].copy()

    h33_ct0_gb = data["h3.3_gene_body_ct0"].values
    h33_ct0_pm = data["h3.3_promoters_ct0"].values
    k27ac_ct0 = data["h3k27ac_ct0"].values
    k9ac_ct0 = data["h3k9ac_ct0"].values
    k4me3_ct0 = data["h3k4me3_ct0"].values
    k4me1_ct0 = data["h3k4me1_ct0"].values
    k36me3_gb_ct0 = data["h3k36me3_gene_body_ct0"].values
    k79me2_gb_ct0 = data["h3k79me2_gene_body_ct0"].values
    rnapol2_promoter_ct0 = data["rnapol2_promoter_ct0"].values
    per2_promoters_ct0 = data["per2_promoters_ct0"].values
    per1_promoters_ct0 = data["per1_promoters_ct0"].values
    per1_ct0 = data["per1_ct0"].values
    per2_ct0 = data["per2_ct0"].values

    X = np.concatenate([
        h33_ct0_gb.reshape(-1, 1),
        h33_ct0_pm.reshape(-1, 1),
        k27ac_ct0.reshape(-1, 1),
        k9ac_ct0.reshape(-1, 1),
        k4me3_ct0.reshape(-1, 1),
        k4me1_ct0.reshape(-1, 1),
        k36me3_gb_ct0.reshape(-1, 1),
        k79me2_gb_ct0.reshape(-1, 1),
        per1_promoters_ct0.reshape(-1, 1),
        per2_promoters_ct0.reshape(-1, 1),
        rnapol2_promoter_ct0.reshape(-1, 1),
        per1_ct0.reshape(-1, 1),
        per2_ct0.reshape(-1, 1)
    ], axis=1)

    features = [
        "h3.3_gene_body_ct0",
        "h3.3_promoters_ct0",
        "h3k27ac_ct0",
        "h3k9ac_ct0",
        "h3k4me3_ct0",
        "h3k4me1_ct0",
        "h3k36me3_gene_body_ct0",
        "h3k79me2_gene_body_ct0",
        "per1_promoters_ct0",
        "per2_promoters_ct0",
        "rnapol2_promoter_ct0",
        "per1_gene_body_ct0",
        "per2_gene_body_ct0"
    ]

    print("\nNumber of features:", len(features))

    X_train = train_df[features].values
    X_test = test_df[features].values

    y_train = train_df["label"].values
    y_test = test_df["label"].values

    scalar_X = RobustScaler()
    X_train_scaled = scalar_X.fit_transform(X_train)
    X_test_scaled = scalar_X.transform(X_test)

    model = RandomForestClassifier(
        class_weight="balanced",
        max_depth=None,
        max_features="sqrt",
        min_samples_leaf=2,
        min_samples_split=5,
        n_estimators=500,
        random_state=42,
        n_jobs=-1
    )


    model.fit(X_train_scaled, y_train)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob >= 0.42).astype(int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


    scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

    print("F1 per fold: ", scores)
    print("Mean F1 across 5 folds: ", scores.mean())
    print("Std of F1 across 5 folds: ", scores.std())

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


    scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")

    print("Accuracy per fold: ", scores)
    print("Mean Accuracy across 5 folds: ", scores.mean())
    print("Std of Accuracy across 5 folds: ", scores.std())


    pickle_object = {
        "model": model,
        "scaler_X": scalar_X,
        "feature_names": features,
        "feature_columns": features,
        "target_column": "label",
        "training_group": "All genes excluding test set genes",
    }

    pickle_file = (
        "/home/group_nithya01/shreya/2610/allfeatures/"
        "classifier_all_features.pkl"
    )

    with open(pickle_file, "wb") as file:
        pickle.dump(
            pickle_object,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print("\nPickle object saved as:")
    print(pickle_file)

    f1score = f1_score(y_test, y_pred)
    print("\nF1:", f1score)

    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=3))


    plot_confusion_matrix(y_test, y_pred, classes=model.classes_)

    test_names_shuffled = test_df["name"]
    test_names_shuffled.to_csv(
        # "/home/group_nithya01/shreya/test_shap_clock_genes.csv",
        "/home/group_nithya01/shreya/test_shap_genes_1.csv",
        index=False,
        header=True
    )

    shap_explain(model, X_test_scaled, features)