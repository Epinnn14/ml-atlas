// Every lesson visual, by the name used in <!-- viz: name --> markers. Each part of the course is
// its own chunk, loaded the first time one of its visuals is shown.
import { lazy, type ComponentType } from "react";

type Loader = () => Promise<Record<string, ComponentType<Record<string, string>>>>;
const foundations: Loader = () => import("./foundations.tsx") as never;
const supervised: Loader = () => import("./supervised.tsx") as never;
const unsupervised: Loader = () => import("./unsupervised.tsx") as never;
const deep: Loader = () => import("./deep.tsx") as never;
const advanced: Loader = () => import("./advanced.tsx") as never;

const TABLE: Record<string, [Loader, string]> = {
  "learning-loop": [foundations, "LearningLoop"],
  "broadcast": [foundations, "Broadcast"],
  "matrix-2d": [foundations, "Matrix2D"],
  "gradient-field": [foundations, "GradientField"],
  "bayes-grid": [foundations, "BayesGrid"],
  "sample-means": [foundations, "SampleMeans"],
  "gd-valley": [foundations, "GDValley"],
  "scaling": [foundations, "Scaling"],
  "entropy": [foundations, "Entropy"],
  "least-squares": [supervised, "LeastSquares"],
  "poly-degree": [supervised, "PolyDegree"],
  "ridge-path": [supervised, "RidgePath"],
  "sigmoid-1d": [supervised, "Sigmoid1D"],
  "softmax": [supervised, "Softmax"],
  "threshold": [supervised, "Threshold"],
  "kfold": [supervised, "KFold"],
  "knn": [supervised, "KNN"],
  "naive-bayes": [supervised, "NaiveBayes"],
  "tree-split": [supervised, "TreeSplit"],
  "bagging": [supervised, "Bagging"],
  "boosting": [supervised, "Boosting"],
  "svm-margin": [supervised, "SVMMargin"],
  "kmeans": [unsupervised, "KMeans"],
  "dbscan": [unsupervised, "DBSCAN"],
  "gmm-1d": [unsupervised, "GMM1D"],
  "pca": [unsupervised, "PCA"],
  "swiss-roll": [unsupervised, "SwissRoll"],
  "anomalies": [unsupervised, "Anomalies"],
  "perceptron": [deep, "Perceptron"],
  "xor-net": [deep, "XorNet"],
  "comp-graph": [deep, "CompGraph"],
  "optimizers": [deep, "Optimizers"],
  "init-depth": [deep, "InitDepth"],
  "dropout": [deep, "Dropout"],
  "convolution": [deep, "Convolution"],
  "unrolled-rnn": [deep, "UnrolledRNN"],
  "embeddings": [deep, "Embeddings"],
  "attention": [deep, "Attention"],
  "transformer-block": [deep, "TransformerBlock"],
  "latent": [deep, "Latent"],
  "gan-1d": [deep, "GAN1D"],
  "diffusion": [deep, "Diffusion"],
  "bayes-line": [advanced, "BayesLine"],
  "gp": [advanced, "GP"],
  "seasonal": [advanced, "Seasonal"],
  "matrix-factorization": [advanced, "MatrixFactorization"],
  "bandits": [advanced, "Bandits"],
  "grid-world": [advanced, "GridWorld"],
  "policy-gradient": [advanced, "PolicyGradient"],
  "message-passing": [advanced, "MessagePassing"],
  "bpe": [advanced, "BPE"],
  "next-token": [advanced, "NextToken"],
  "contributions": [advanced, "Contributions"],
  "reliability": [advanced, "Reliability"],
  "simpson": [advanced, "Simpson"],
  "drift": [advanced, "Drift"],
};

const cache = new Map<string, ComponentType<Record<string, string>>>();
/** The component for a visual, or null for an unknown name. */
export function vizComponent(name: string): ComponentType<Record<string, string>> | null {
  const entry = TABLE[name];
  if (!entry) return null;
  if (!cache.has(name)) cache.set(name, lazy(() => entry[0]().then((m) => ({ default: m[entry[1]] }))));
  return cache.get(name)!;
}
