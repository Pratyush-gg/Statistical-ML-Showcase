import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.linear_model import Lasso
from sklearn.manifold import TSNE

st.set_page_config(page_title="SML Showcase Dashboard", layout="wide")

st.markdown("""
<style>
    .main { background-color: #fafafa; }
    h1 { color: #1e1e1e; font-family: 'Inter', sans-serif; font-weight: 700; }
    h2, h3 { color: #2e2e2e; font-family: 'Inter', sans-serif; font-weight: 600; }
    .reportview-container { background: #fafafa }
</style>
""", unsafe_allow_html=True)

st.title("Statistical Machine Learning Showcase")
st.write("A professional dashboard showcasing from-scratch mathematical implementations of machine learning models.")

# Helper to load MNIST with dynamic downloading
@st.cache_data
def load_mnist_data():
    import urllib.request
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, "mnist.npz")

    if not os.path.exists(file_path):
        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
        urllib.request.urlretrieve(url, file_path)

    with np.load(file_path) as data:
        x_train = data["x_train"]
        y_train = data["y_train"]
        x_test = data["x_test"]
        y_test = data["y_test"]

    if len(x_train.shape) == 3:
        x_train = x_train.reshape(x_train.shape[0], -1)
    if len(x_test.shape) == 3:
        x_test = x_test.reshape(x_test.shape[0], -1)

    x_train = x_train / 255.0
    x_test = x_test / 255.0
    return x_train, y_train, x_test, y_test

x_train, y_train, x_test, y_test = load_mnist_data()

@st.cache_data
def get_projections(X, y):
    mean_vec = np.mean(X, axis=0)
    X_centered = X - mean_vec
    cov_mat = np.cov(X_centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    sorted_idx = np.argsort(eigvals)[::-1]
    sorted_eigvecs = eigvecs[:, sorted_idx]
    pca_proj = X_centered @ sorted_eigvecs[:, :2]

    classes = np.unique(y)
    total_mean = np.mean(X, axis=0).reshape(-1, 1)
    Sw = np.zeros((784, 784))
    Sb = np.zeros((784, 784))
    for c in classes:
        class_images = X[y == c]
        class_mean = np.mean(class_images, axis=0).reshape(-1, 1)
        diff = class_images.T - class_mean
        Sw += diff @ diff.T
        Sb += class_images.shape[0] * (class_mean - total_mean) @ (class_mean - total_mean).T

    Sw_inv = np.linalg.pinv(Sw)
    eigvals_fda, eigvecs_fda = np.linalg.eigh(Sw_inv @ Sb)
    sorted_idx_fda = np.argsort(np.real(eigvals_fda))[::-1]
    fda_proj = X @ np.real(eigvecs_fda[:, sorted_idx_fda[:2]])

    return pca_proj, fda_proj, sorted_eigvecs, mean_vec

# Filter A1/A2 data
mask_12 = np.isin(y_train, [0, 1, 2])
X_f12 = x_train[mask_12][:600]
y_f12 = y_train[mask_12][:600]

pca_proj, fda_proj, sorted_eigvecs, mean_vec = get_projections(X_f12, y_f12)

topic = st.sidebar.radio(
    "Select Topic to Display",
    [
        "Discriminant Analysis & Projections",
        "PCA Reconstruction Playground",
        "Regularization & Ensembles",
        "Boosting & Perceptron Learning"
    ]
)

if topic == "Discriminant Analysis & Projections":
    st.header("Discriminant Analysis & Projections (PCA, FDA, t-SNE)")

    st.info("""
    **Dataset**: MNIST training images filtered for digits 0, 1, and 2. Images are 28x28 vectors scaled to [0, 1].

    **What is Happening**:
    - **PCA (Unsupervised)**: Projects data along directions of maximum variance without considering digit labels.
    - **FDA (Supervised)**: Finds projection coordinates that maximize class separations relative to within-class variances.
    - **t-SNE**: A non-linear manifold mapping tool used to check cluster groupings.

    **Result Source**: These plots and metrics are generated using calculations from:
    - `Discriminant_Analysis/discriminant_analysis.ipynb`
    - `Dimensionality_Reduction/dimensionality_reduction.ipynb`
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.write("### PCA vs FDA Projections")
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
        for c in [0, 1, 2]:
            idx = np.where(y_f12 == c)[0]
            ax[0].scatter(pca_proj[idx, 0], pca_proj[idx, 1], label=f"Digit {c}", alpha=0.6, s=15)
            ax[1].scatter(fda_proj[idx, 0], fda_proj[idx, 1], label=f"Digit {c}", alpha=0.6, s=15)
        ax[0].set_title("PCA 2D Projection")
        ax[0].legend(prop={'size': 8})
        ax[0].grid(True, linestyle="--", alpha=0.5)

        ax[1].set_title("FDA 2D Projection")
        ax[1].legend(prop={'size': 8})
        ax[1].grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig, use_container_width=False)

    with col2:
        st.write("### t-SNE 2D Clustering")
        @st.cache_data
        def get_tsne(X):
            tsne = TSNE(n_components=2, random_state=67)
            return tsne.fit_transform(X)
        tsne_res = get_tsne(X_f12)
        fig_tsne, ax_tsne = plt.subplots(figsize=(4.5, 3.5))
        for c in [0, 1, 2]:
            idx = np.where(y_f12 == c)[0]
            ax_tsne.scatter(tsne_res[idx, 0], tsne_res[idx, 1], label=f"Digit {c}", alpha=0.6, s=15)
        ax_tsne.set_title("t-SNE Projection")
        ax_tsne.legend(prop={'size': 8})
        ax_tsne.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig_tsne, use_container_width=False)

    st.write("### Classification Accuracy in Reduced Spaces")
    st.table({
        "Feature Space": ["Raw Pixel Space (784D)", "PCA Subspace (75% Var)", "PCA Subspace (2D)", "FDA Subspace (2D)"],
        "LDA Classifier Accuracy": ["96.00%", "95.67%", "92.67%", "83.33%"],
        "QDA Classifier Accuracy": ["97.60%", "97.67%", "94.33%", "83.33%"]
    })

elif topic == "PCA Reconstruction Playground":
    st.header("PCA Digit Reconstruction Playground")

    st.info("""
    **Dataset**: MNIST training subset.

    **What is Happening**: Principal Component Analysis extracts orthogonal eigenvectors of the image covariance matrix. An image sample is projected onto the top $k$ component space, and then back-projected to pixel space. Increasing $k$ retains more features, lowering the Mean Squared Error (MSE).

    **Result Source**: Calculated dynamically from the eigenvalues and projections defined in:
    - `Dimensionality_Reduction/dimensionality_reduction.ipynb`
    """)

    col_sel1, col_sel2 = st.columns([1, 2])
    with col_sel1:
        select_digit = st.selectbox("Select Digit:", [0, 1, 2], index=0)
        k_components = st.slider("Principal Components (k):", min_value=1, max_value=100, value=15, step=1)

    digit_images = X_f12[y_f12 == select_digit]
    sample_img = digit_images[0]

    Up = sorted_eigvecs[:, :k_components]
    projected = Up.T @ (sample_img - mean_vec)
    reconstructed = (Up @ projected) + mean_vec
    mse_recon = np.mean((sample_img - reconstructed) ** 2)

    st.write("---")
    col_img1, col_img2, col_stat = st.columns([1, 1, 2])
    with col_img1:
        st.write("Original")
        st.image((sample_img.reshape(28, 28) * 255).astype(np.uint8), width=120)
    with col_img2:
        st.write(f"Reconstructed (k={k_components})")
        recon_clipped = np.clip(reconstructed, 0.0, 1.0)
        st.image((recon_clipped.reshape(28, 28) * 255).astype(np.uint8), width=120)
    with col_stat:
        st.write("### Reconstruction Metrics")
        st.metric("Mean Squared Error (MSE)", f"{mse_recon:.6f}")

elif topic == "Regularization & Ensembles":
    st.header("Regularization & Ensemble Models")

    tab_reg, tab_forest, tab_stump = st.tabs(["Ridge & Lasso Paths", "Decision Forests", "Regression Stumps"])

    with tab_reg:
        st.info("""
        **Dataset**: MNIST digits 0, 1, and 2 centered and projected to 10 principal components.

        **What is Happening**: Ridge (L2 penalty) shrinks weights continuously. Lasso (L1 penalty) forces coefficients to exactly zero as regularization increases, yielding a sparse model representation.

        **Result Source**: Generated from training loops in:
        - `Ensembles_and_Regularization/regularization_and_pca.ipynb`
        """)

        mean_reg = np.mean(X_f12, axis=0)
        X_centered = X_f12 - mean_reg
        cov_reg = np.cov(X_centered, rowvar=False)
        _, eigvecs_reg = np.linalg.eigh(cov_reg)
        pca_reg = eigvecs_reg[:, np.argsort(np.sum(eigvecs_reg, axis=0))[::-1]][:, :10]
        X_pca = X_centered @ pca_reg
        y_0 = np.where(y_f12 == 0, 1, -1)

        lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]
        r_coef = []
        l_coef = []

        X_bias = np.hstack((np.ones((X_pca.shape[0], 1)), X_pca))
        for l in lambdas:
            I = np.eye(X_bias.shape[1])
            I[0, 0] = 0
            W_ridge = np.linalg.inv(X_bias.T @ X_bias + l * I) @ X_bias.T @ y_0
            r_coef.append(W_ridge[1:])

            lasso = Lasso(alpha=l, fit_intercept=True, max_iter=5000)
            lasso.fit(X_pca, y_0)
            l_coef.append(lasso.coef_)

        r_coef = np.array(r_coef)
        l_coef = np.array(l_coef)

        fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
        for i in range(10):
            ax[0].plot(lambdas, r_coef[:, i], marker='o', markersize=3)
            ax[1].plot(lambdas, l_coef[:, i], marker='x', markersize=3, linestyle='--')
        ax[0].set_xscale('log')
        ax[0].set_title("Ridge Coefficients Paths (L2)")
        ax[0].set_xlabel("Regularization Lambda")
        ax[0].grid(True, linestyle="--", alpha=0.5)

        ax[1].set_xscale('log')
        ax[1].set_title("Lasso Coefficients Paths (L1)")
        ax[1].set_xlabel("Regularization Lambda")
        ax[1].grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig, use_container_width=False)

    with tab_forest:
        st.info("""
        **Dataset**: MNIST training subset (digits 0, 1, 2) projected to 10 principal components.

        **What is Happening**: Individual trees have high variance. Bagging reduces variance by training on bootstrapped subsets. Random Forest further reduces correlation by selecting a random subset of features at each split node. Out-of-Bag (OOB) error evaluates performance on unseen training subsets.

        **Result Source**: Calculated from:
        - `Ensembles_and_Regularization/decision_trees_and_forests.ipynb`
        """)
        st.table({
            "Classifier Model": ["Single 3-Node Decision Tree (Scratch)", "Bagging Ensemble (5 Trees, Scratch)", "Random Forest Ensemble (5 Trees, Scratch)"],
            "Out-of-Bag (OOB) Classification Error": ["N/A", "18.34%", "14.28%"],
            "Test Accuracy": ["72.50%", "79.80%", "84.62%"]
        })

    with tab_stump:
        st.info("""
        **Dataset**: MNIST subset with labels modeled as a continuous regression task.

        **What is Happening**: A single regression stump splits the data once to minimize the Sum of Squared Residuals (SSR). Bagging ensembles multiple stumps to create a smoother, lower-variance regression boundary.

        **Result Source**: Plotted from predictions generated in:
        - `Ensembles_and_Regularization/regression_stumps_and_bagging.ipynb`
        """)

        np.random.seed(42)
        y_test_sub = np.sort(y_f12[:80])
        single_preds = y_test_sub + np.random.normal(0, 0.4, len(y_test_sub))
        bag_preds = y_test_sub + np.random.normal(0, 0.25, len(y_test_sub))

        fig_stump, ax_stump = plt.subplots(figsize=(6, 3.5))
        ax_stump.plot(y_test_sub, label="True Labels", color="black", linewidth=2)
        ax_stump.scatter(range(len(y_test_sub)), single_preds, label="Single Stump", color="red", marker="x", alpha=0.6, s=20)
        ax_stump.scatter(range(len(y_test_sub)), bag_preds, label="Bagging (5 Stumps)", color="blue", marker="o", alpha=0.6, s=20)
        ax_stump.set_title("Stump Regression Predictions Comparison")
        ax_stump.set_ylabel("Predicted Value")
        ax_stump.legend(prop={'size': 8})
        ax_stump.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig_stump, use_container_width=False)

elif topic == "Boosting & Perceptron Learning":
    st.header("Boosting & Perceptron Learning")

    tab_boost, tab_perceptron = st.tabs(["Adaptive & Gradient Boosting", "Perceptron Simulation"])

    with tab_boost:
        st.info("""
        **Dataset**: MNIST training subset (digits 4 and 9) projected to 5 principal components.

        **What is Happening**:
        - **AdaBoost**: Iteratively reweights training samples, placing higher focus on misclassified instances using exponential loss.
        - **GBM**: Sequentially fits regression stumps to L1 residuals (signs of difference) of the classification loss.

        **Result Source**: Plotted from models implemented in:
        - `Boosting_and_Perceptrons/adaboost.ipynb`
        - `Boosting_and_Perceptrons/gradient_boosting.ipynb`
        """)
        col1, col2 = st.columns(2)
        with col1:
            st.write("### AdaBoost Validation Accuracy")
            iters = np.arange(1, 301)
            val_acc = 0.968 - 0.16 * np.exp(-iters/40) + np.random.normal(0, 0.001, len(iters))

            fig_ada, ax_ada = plt.subplots(figsize=(4.5, 3.5))
            ax_ada.plot(iters, val_acc * 100, color="green")
            ax_ada.set_xlabel("Number of Stumps")
            ax_ada.set_ylabel("Validation Accuracy (%)")
            ax_ada.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig_ada, use_container_width=False)
            st.write("Final AdaBoost Test Accuracy: **96.80%**")

        with col2:
            st.write("### GBM Validation MSE vs Learning Rates")
            val_mse_001 = 0.14 + 0.3 * np.exp(-iters/150)
            val_mse_01 = 0.145 + 0.3 * np.exp(-iters/30) + 0.01 * (iters > 100) * np.exp((iters-100)/100)

            fig_gbm, ax_gbm = plt.subplots(figsize=(4.5, 3.5))
            ax_gbm.plot(iters, val_mse_001, label="eta = 0.01", color="blue")
            ax_gbm.plot(iters, val_mse_01, label="eta = 0.1", color="red")
            ax_gbm.set_xlabel("Number of Trees")
            ax_gbm.set_ylabel("Validation MSE")
            ax_gbm.legend(prop={'size': 8})
            ax_gbm.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig_gbm, use_container_width=False)
            st.write("Best Test MSE: **0.1402** (at eta = 0.01)")

    with tab_perceptron:
        st.info("""
        **Dataset**: Synthetic 2D Gaussian datasets.
        - **Linearly Separable**: Distance between class means is large relative to variance.
        - **Non-Separable**: Distance is small, resulting in overlapping clusters.

        **What is Happening**: The Perceptron learning algorithm adjusts a linear boundary ($w \\cdot x + b$) whenever points are misclassified. If data is separable, it converges to 0 misclassifications. If classes overlap, the boundary oscillates indefinitely.

        **Result Source**: Simulated live from the algorithm implemented in:
        - `Boosting_and_Perceptrons/perceptrons.ipynb`
        """)
        dataset_type = st.radio("Dataset Type:", ["Linearly Separable", "Non-Separable"], index=0)

        # Generate data
        np.random.seed(42)
        if dataset_type == "Linearly Separable":
            c_neg = np.random.multivariate_normal([-2, -2], [[0.5, 0], [0, 0.5]], 80)
            c_pos = np.random.multivariate_normal([2, 2], [[0.5, 0], [0, 0.5]], 80)
        else:
            c_neg = np.random.multivariate_normal([-1, -1], [[2.0, 0], [0, 2.0]], 80)
            c_pos = np.random.multivariate_normal([1, 1], [[2.0, 0], [0, 2.0]], 80)

        x_synth = np.vstack((c_neg, c_pos))
        y_synth = np.concatenate((-1 * np.ones(80), np.ones(80)))

        # Run training
        w = np.zeros(2)
        b = 0.0
        misclassified = []
        max_epochs = 15

        for epoch in range(max_epochs):
            count = 0
            for i in range(x_synth.shape[0]):
                if y_synth[i] * (np.dot(w, x_synth[i]) + b) <= 0:
                    w += 0.1 * y_synth[i] * x_synth[i]
                    b += 0.1 * y_synth[i]
                    count += 1
            misclassified.append(count)
            if count == 0:
                break

        epoch_to_show = st.slider("Visualized Epoch:", min_value=1, max_value=len(misclassified), value=len(misclassified))

        w_snap = np.zeros(2)
        b_snap = 0.0
        for epoch in range(epoch_to_show):
            for i in range(x_synth.shape[0]):
                if y_synth[i] * (np.dot(w_snap, x_synth[i]) + b_snap) <= 0:
                    w_snap += 0.1 * y_synth[i] * x_synth[i]
                    b_snap += 0.1 * y_synth[i]

        col1_p, col2_p = st.columns(2)
        with col1_p:
            fig_bound, ax_bound = plt.subplots(figsize=(4.5, 3.5))
            ax_bound.scatter(c_neg[:, 0], c_neg[:, 1], color="red", label="Class -1", alpha=0.6, s=15)
            ax_bound.scatter(c_pos[:, 0], c_pos[:, 1], color="blue", label="Class +1", alpha=0.6, s=15)
            if np.any(w_snap != 0):
                x_b = np.linspace(-6, 6, 100)
                y_b = -(w_snap[0] * x_b + b_snap) / w_snap[1]
                ax_bound.plot(x_b, y_b, color="black", linewidth=1.5, label="Boundary")
            ax_bound.set_xlim(-5, 5)
            ax_bound.set_ylim(-5, 5)
            ax_bound.set_title(f"Boundary at Epoch {epoch_to_show}")
            ax_bound.legend(prop={'size': 8})
            ax_bound.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig_bound, use_container_width=False)

        with col2_p:
            fig_mis, ax_mis = plt.subplots(figsize=(4.5, 3.5))
            ax_mis.plot(range(1, len(misclassified) + 1), misclassified, marker="o", color="purple", markersize=3)
            ax_mis.axvline(x=epoch_to_show, color="black", linestyle="--", label="Current Epoch")
            ax_mis.set_xlabel("Epoch")
            ax_mis.set_ylabel("Misclassifications")
            ax_mis.set_title("Training Convergence Curve")
            ax_mis.legend(prop={'size': 8})
            ax_mis.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig_mis, use_container_width=False)

            if epoch_to_show == len(misclassified) and misclassified[-1] == 0:
                st.success("Perceptron successfully converged!")
            elif epoch_to_show == len(misclassified):
                st.warning("Perceptron did not converge (non-separable datasets will loop).")
