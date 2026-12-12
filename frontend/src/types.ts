export type Dataset = {
  slug: string;
  name: string;
  description: string;
  classification_type: "binary" | "multiclass";
  target_column: string;
  source_url: string;
};

export type ModelCode =
  | "naive_bayes"
  | "decision_tree"
  | "random_forest"
  | "xgboost"
  | "svm";

export type ModelType = {
  code: string;
  name: string;
};

export type Health = {
  status: "ok";
  service: string;
  api_version: string;
};

export type LoadState = "loading" | "ready" | "error";

export type Distribution = {count: number; percent: number};
export type Exploration = {
  n_rows: number; n_features: number; numeric_features: string[];
  categorical_features: string[]; missing_values: Record<string, Distribution>;
  class_distribution: Record<string, Distribution>; positive_class: string;
};
export type CVScore = {accuracy_mean: number; accuracy_std: number; f1_mean: number; f1_std: number};
export type SearchScore = CVScore & {params: Record<string, unknown>; rank: number};
export type Metrics = {
  accuracy: number; precision: number; recall: number; f1: number;
  confusion_matrix: {tn: number; fp: number; fn: number; tp: number};
  roc: {fpr: number[]; tpr: number[]; auc: number};
  feature_importance: {feature: string; importance: number; std: number}[];
  train_rows: number; test_rows: number; positive_class: string;
};
export type Experiment = {
  id: number; dataset: string; algorithm: ModelCode; queued: boolean; status: "pending"|"running"|"completed"|"failed";
  best_params: Record<string, unknown>; cv_results: {baseline?: CVScore; search?: SearchScore[]};
  test_results: Partial<Metrics>; error_message: string; created_at: string;
};
export type SavedModel = {
  id: number; experiment_id: number; dataset: string; algorithm: ModelCode;
  feature_schema: Record<string, {type: "number"} | {type: "category"; choices: string[]}>;
};
export type Prediction = {model_id: number; class: number; churn_probability: number; confidence: number};
