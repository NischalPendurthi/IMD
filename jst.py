import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from dataclasses import dataclass

class JST:
    """
    Joint Surrogate Tree (JST) for interpretable model differencing.
    
    Formal Definition:
    JST = (V = Vdt ∪ Vo, E = Edt ∪ Eo) where:
    - Vdt: Decision nodes with shared split conditions
    - Vo: Or-nodes where models diverge (vₒ ∈ Vo has children vₒ¹, vₒ²)
    - Edt: Decision edges (f ≤ t or f > t)
    - Eo: Divergence edges to model-specific subtrees
    
    Diff Regions R defined per:
    R = {pc(l₁) ∧ pc(l₂) | lᵢ ∈ leaves(vₒⁱ), label(l₁)≠label(l₂), vₒ ∈ Vo}
    """
    def __init__(self, max_depth=6, min_samples_split=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
    
    def gini_impurity(self, y):
        """Compute Gini impurity for a single set of labels."""
        if len(y) == 0:
            return 0
        p = np.mean(y)
        return 1 - (p**2 + (1-p)**2)

    def combined_gini(self, y1, y2):
        """Compute combined Gini impurity for two models."""
        # Make sure the arrays have the same length
        assert len(y1) == len(y2)
        
        # Calculate agreement ratio
        agreement = np.mean(y1 == y2)
        disagreement = 1 - agreement
        
        # Add impurity from each model
        impurity1 = self.gini_impurity(y1)
        impurity2 = self.gini_impurity(y2)
        
        # Return weighted combined impurity with emphasis on disagreement
        return (impurity1 + impurity2)*(1+disagreement)

    def entropy(self, y):
        """Standard entropy for a single model."""
        if len(y) == 0:
            return 0
        p = np.mean(y)
        if p in [0, 1]:
            return 0
        return -p * np.log2(p) - (1-p) * np.log2(1-p)

    def get_entropy_split(self, y_predict, y_real):
        """
        Calculate weighted entropy after a split
        y_predict: boolean array representing the split
        y_real: target values
        """
        y_left = y_real[y_predict]
        y_right = y_real[~y_predict]
        
        n_l = len(y_left)
        n_r = len(y_right)
        n = n_l + n_r
        
        if n == 0:
            return 0
        
        p_left = n_l / n
        p_right = n_r / n
        
        return p_left * self.entropy(y_left) + p_right * self.entropy(y_right)

    def find_best_split(self, X, y1, y2, min_samples_split):
        """Find best split using average entropy of both models."""
        best = {
            "feature": None, 
            "threshold": None, 
            "impurity": float('inf'),
            "left_impurity": None,
            "right_impurity": None,
            "left_weight": None,
            "right_weight": None
        }
        
        for feature in X.columns:
            # Convert to numpy array for faster computation
            feature_values = X[feature].to_numpy()
            unique_values = np.unique(feature_values)
            
            # For continuous features, use percentiles to reduce computation
            if len(unique_values) > 10:
                percentiles = np.percentile(feature_values, [25, 50, 75])
                thresholds = np.unique(percentiles)
            else:
                thresholds = unique_values
                
            for thresh in thresholds:
                mask = feature_values <= thresh
                
                # Skip trivial splits
                if mask.sum() < min_samples_split or (~mask).sum() < min_samples_split:
                    continue
                    
                # Calculate entropy for each model
                entropy1 = self.get_entropy_split(mask, y1)
                entropy2 = self.get_entropy_split(mask, y2)
                assert len(y1) == len(y2)
                
                # Average entropy of both models
                combined_entropy = ((entropy1 + entropy2) / 2)
                # combined_entropy = self.combined_gini(y1,y2)
                
                # Calculate weights
                total = len(y1)
                left_weight = mask.sum() / total
                right_weight = (~mask).sum() / total
                
                if combined_entropy < best["impurity"]:
                    best.update({
                        "feature": feature,
                        "threshold": thresh,
                        "impurity": combined_entropy,
                        "left_impurity": (entropy1, entropy2),
                        "right_impurity": (
                            self.get_entropy_split(~mask, y1),
                            self.get_entropy_split(~mask, y2)
                        ),
                        "left_weight": left_weight,
                        "right_weight": right_weight
                    })
                    
                    # Early exit if perfect split found
                    if combined_entropy == 0:
                        return best
        
        return best

    def find_single_model_split(self, X, y, min_samples_split):
        """Find best split using entropy for a single model (matching original criteria)."""
        best = {"feature": None, "threshold": None, "impurity": float('inf')}
        
        # Convert to numpy arrays for consistency with original implementation
        if isinstance(X, pd.DataFrame):
            x_np = X.to_numpy()
        else:
            x_np = X
            
        if isinstance(y, pd.Series):
            y_np = y.to_numpy()
        else:
            y_np = y
        
        for col_idx, feature in enumerate(X.columns):
            # Get feature values as numpy array
            feature_values = x_np[:, col_idx]
            unique_values = np.unique(feature_values)
            
            # Calculate split points exactly as in original code
            split_points = (unique_values[:-1] + unique_values[1:]) / 2
            
            for threshold in split_points:
                # Create boolean mask for split
                left_mask = feature_values <= threshold
                
                # Skip splits that don't meet minimum samples requirement
                if left_mask.sum() < min_samples_split or (~left_mask).sum() < min_samples_split:
                    continue
                    
                # Calculate entropy using get_entropy_split to match original exactly
                current_entropy = self.get_entropy_split(left_mask, y_np)
                
                # Update best split if we found a better one
                if current_entropy < best["impurity"]:
                    best.update({
                        "feature": feature,
                        "threshold": threshold,
                        "impurity": current_entropy
                    })
                    
                    # Early exit if perfect split found (entropy = 0)
                    if current_entropy == 0:
                        return best
        
        return best

    def pure_pred(self, y):
        return len(np.unique(y)) == 1
    
    def should_diverge(self, node, current_depth, max_depth, min_pure_ratio=0.95):
        """Determine if we should switch to model-specific splits."""
        # Check agreement between models
        y1 = node["data"]["y1"]
        y2 = node["data"]["y2"]
        agreement_ratio = np.mean(y1 == y2)
        
        return (
            current_depth >= max_depth // 2 or  # Halfway through tree
            self.pure_pred(y1) or self.pure_pred(y2) or
            # agreement_ratio < (1 - min_pure_ratio)  # Models significantly disagree
            len(y1) < 20  # Too few samples
        )

    
    def _create_path_condition(self, path):
        """Convert path to formal logical condition"""
        conditions = []
        for step in path:
            if step.startswith("NOT"):
                feature, val = step[4:].split("<=")
                conditions.append(f"{feature.strip()} > {val.strip()}")
            else:
                conditions.append(step)
        return " AND ".join(conditions)
    
    def _build_node(self, X, y1, y2, depth, path, feature=None, threshold=None):
        """Initialize a node dictionary with all necessary data."""
        agreement = np.mean(y1 == y2)
        is_pure = agreement == 1 and self.pure_pred(y1)  # pure means pure
        
        node = {
            "data": {"X": X, "y1": y1, "y2": y2},
            "path": path,
            "depth": depth,
            "is_pure": is_pure,
            "agreement": agreement,
            "m1_pred": np.mean(y1),
            "m2_pred": np.mean(y2),
            "samples": len(X),
            "feature": feature,  # Add feature name
            "threshold": threshold,  # Add split threshold
            "is_leaf": False,  # Initialize as non-leaf
            "left": None,  # Initialize children
            "right": None,
            "path_condition": self._create_path_condition(path),
        }
        
        return node

    def _fit_tree(self, X, y1, y2, depth, path, diverged=False):
        """Build the joint surrogate tree recursively."""
        # Create the current node (initialize without feature/threshold)
        node = self._build_node(X, y1, y2, depth, path)
        
        # Stopping conditions
        if (depth >= self.max_depth or 
            node["is_pure"] or 
            len(X) < self.min_samples_split):
            node["is_leaf"] = True
            return node
        
        # Check if we should diverge models at this point
        node["should_diverge"] = self.should_diverge(node, depth, self.max_depth)
        
        if node["should_diverge"] and not diverged:
            # Create separate trees for each model
            node["is_diverged"] = True
            node["m1_tree"] = self._fit_single_model(X, y1, depth, path + ["Model 1"])
            node["m2_tree"] = self._fit_single_model(X, y2, depth, path + ["Model 2"])
            return node
        
        # Find best split for combined criteria
        best_split = self.find_best_split(X, y1, y2, self.min_samples_split)
        
        if best_split["feature"] is None:
            # No valid split found
            node["is_leaf"] = True
            return node
        
        # Update node with split information
        node.update({
            "feature": best_split["feature"],
            "threshold": best_split["threshold"],
            "impurity": best_split["impurity"],
            "left_impurity": best_split["left_impurity"],
            "right_impurity": best_split["right_impurity"]
        })
        
        # Create masks for the split
        left_mask = X[best_split["feature"]] <= best_split["threshold"]
        right_mask = ~left_mask
        
        # Create child nodes with feature/threshold info
        split_description = f"{best_split['feature']} <= {best_split['threshold']:.4f}"
        node["left"] = self._fit_tree(
            X[left_mask], y1[left_mask], y2[left_mask],
            depth + 1, path + [split_description], diverged
        )
        
        node["right"] = self._fit_tree(
            X[right_mask], y1[right_mask], y2[right_mask],
            depth + 1, path + [f"NOT {split_description}"], diverged
        )
        
        return node

    def _fit_single_model(self, X, y, depth, path):
        """Build a decision tree for a single model."""
        # Create the current node (initialize without feature/threshold)
        node = {
            "data": {"X": X, "y": y},
            "path": path,
            "depth": depth,
            "samples": len(X),
            "prediction": np.mean(y),
            "is_leaf": False,
            "left": None,
            "right": None
        }
        
        # Stopping conditions
        if (depth >= self.max_depth or 
            len(np.unique(y)) == 1 or 
            len(X) < self.min_samples_split):
            node["is_leaf"] = True
            # print(node["path"])
            return node
        
        # Find best split
        best_split = self.find_single_model_split(X, y, self.min_samples_split)
        
        if best_split["feature"] is None:
            # No valid split found
            node["is_leaf"] = True
            print("no valid split")
            return node
        
        # Update node with split information
        node.update({
            "feature": best_split["feature"],
            "threshold": best_split["threshold"],
            "impurity": best_split["impurity"]
        })
        
        # Create masks for the split
        left_mask = X[best_split["feature"]] <= best_split["threshold"]
        right_mask = ~left_mask
        
        # Create child nodes
        split_description = f"{best_split['feature']} <= {best_split['threshold']:.4f}"
        node["left"] = self._fit_single_model(
            X[left_mask], y[left_mask],
            depth + 1, path + [split_description]
        )
        
        node["right"] = self._fit_single_model(
            X[right_mask], y[right_mask],
            depth + 1, path + [f"NOT {split_description}"]
        )
        
        return node
    
    def fit(self, X1, y1, X2, y2):
        """Fit the Joint Surrogate Tree."""
        # Ensure consistent feature sets
        assert X1.equals(X2), "Feature sets must be identical for both models"
        
        # Convert inputs to numpy arrays if needed
        if isinstance(y1, pd.Series):
            y1 = y1.values
        if isinstance(y2, pd.Series):
            y2 = y2.values
            
        self.tree = self._fit_tree(X1, y1, y2, 0, [])
        return self
    
    def find_differences(self, node=None, min_diff=0.1):
        """Find all regions where models disagree."""
        if node is None:
            node = self.tree
            
        differences = []
        
        # Check if this is a leaf or if models disagree
        if node.get("is_leaf", False) or "agreement" in node:
            if node["agreement"] < (1 - min_diff):
                differences.append({
                    "rule": " AND ".join(node["path"]) if node["path"] else "ROOT",
                    "m1_pred": node["m1_pred"],
                    "m2_pred": node["m2_pred"],
                    "agreement": node["agreement"],
                    "samples": node["samples"]
                })
        
        # Handle diverged nodes
        if node.get("is_diverged", False):
            m1_leaves = self._get_leaves(node["m1_tree"])
            m2_leaves = self._get_leaves(node["m2_tree"])
            
            # We can't directly compare leaves from different trees
            # Instead, report overall disagreement in this branch
            diff = {
                "rule": " AND ".join(node["path"]) if node["path"] else "ROOT",
                "m1_pred": node["m1_pred"],
                "m2_pred": node["m2_pred"],
                "agreement": node["agreement"],
                "samples": node["samples"],
                "type": "diverged"
            }
            differences.append(diff)
            
        # Recursively check child nodes
        if "left" in node and node["left"] is not None:
            differences += self.find_differences(node["left"], min_diff)
        if "right" in node and node["right"] is not None:
            differences += self.find_differences(node["right"], min_diff)
            
        return differences
    
    def get_diff_regions(self):
        """Formally extract diff regions per paper definition"""
        diff_regions = []
        
        def traverse(node):
            if node is None:
                return
            if node.get("is_diverged", False):
                # Get all leaf pairs from m1_tree and m2_tree
                m1_leaves = self._get_leaves(node["m1_tree"])
                m2_leaves = self._get_leaves(node["m2_tree"])
                # print(m1_leaves)
                # print(m2_leaves)
                # Compare all leaf pairs
                for l1 in m1_leaves:
                    for l2 in m2_leaves:
                        if (l1['prediction'] > 0.5) != (l2['prediction'] > 0.5):
                            # print(l1['path'], l2['path'])
                            rule = f"{' AND '.join(l1['path'])} AND {' AND '.join(l2['path'])}"
                            diff_regions.append({
                                "rule": rule,
                                "m1_pred": l1['prediction'],
                                "m2_pred": l2['prediction'],
                                "samples": min(l1['samples'], l2['samples'])
                            })
            
            # Recurse through non-diverged nodes
            if "left" in node: traverse(node["left"])
            if "right" in node: traverse(node["right"])
        
        traverse(self.tree)
        return diff_regions
    
    def predict_diff(self, x):
        """
        Predict whether models differ at point x by comparing their predictions.
        
        Parameters:
        - x: Single data point (pd.Series or array-like)
        
        Returns:
        - 1 if models differ at x, 0 otherwise
        """
        def get_model_prediction(node, x, model_key='m1'):
            """Helper to get a model's prediction from any node type"""
            while True:
                if node.get('is_leaf', False):
                    # For regular leaves, use the prediction if available
                    if 'prediction' in node:
                        return node['prediction'] 
                    # For joint nodes, use the model-specific prediction
                    if f'{model_key}_pred' in node:
                        return node[f'{model_key}_pred'] 
                    return False  # Default if no prediction found
                
                if node.get('is_diverged', False):
                    # Follow the appropriate model subtree
                    node = node[f'{model_key}_tree']
                    continue
                    
                # Standard tree traversal
                if x[node['feature']] <= node['threshold']:
                    node = node['left']
                else:
                    node = node['right']
        
        # Get both model predictions
        try:
            m1_pred = get_model_prediction(self.tree, x, 'm1')
            m2_pred = get_model_prediction(self.tree, x, 'm2')
            if ((m1_pred>0.5) != (m2_pred>0.5)):
                print(m1_pred,m2_pred, m1_pred>0.5 != m2_pred>0.5)
            return int((m1_pred>0.5) != (m2_pred>0.5))
        except Exception as e:
            print(f"Prediction error: {str(e)}")
            return 0  # Default to no difference on error
    
    def _get_leaves(self, node):
        """Get all leaf nodes from a tree."""
        if node.get("is_leaf", False):
            return [node]
            
        leaves = []
        if "left" in node and node["left"] is not None:
            leaves += self._get_leaves(node["left"])
        if "right" in node and node["right"] is not None:
            leaves += self._get_leaves(node["right"])
            
        return leaves
    
    def print_m_tree(self, node, indent=0, max_depth=None):
        """
        Print a single‐model subtree.
        Each node is expected to have:
            node["data"]["y"], 
            node["samples"], 
            node["prediction"],
            optional: node["feature"], node["threshold"], node["is_leaf"]
        """
        if node is None:
            return

        # # respect max_depth
        # if max_depth is not None and indent > max_depth:
        #     return

        prefix = "  " * indent

        # leaf
        if node.get("is_leaf", False) or not node.get("left") or not node.get("right") :
            print(f"{prefix}Leaf: {node['samples']} samples")
            print(f"{prefix}  Prediction: {node['prediction']:.2f}")
            # Print purity of this leaf
            values = node["data"]["y"]
            pure = len(np.unique(values)) == 1
            print(f"{prefix}  {'Pure' if pure else 'Impure'} leaf")
            return

        # internal split node
        feature = node.get("feature")
        threshold = node.get("threshold")
        print(f"{prefix}Split: {feature} <= {threshold:.4f}")
        print(f"{prefix}  Samples: {node['samples']}")
        print(f"{prefix}  Prediction: {node['prediction']:.2f}")

        # recurse children
        self.print_m_tree(node.get("left"), indent + 1, max_depth)
        self.print_m_tree(node.get("right"), indent + 1, max_depth)
        
    def print_tree(self, node=None, indent=0, max_depth=None):
        """Print the tree structure."""
        if node is None:
            node = self.tree
            
        # if max_depth is not None and indent > max_depth:
        #     return
            
        prefix = "  " * indent
        
        # Print node information
        if node.get("is_leaf", False):
            print(f"{prefix}Leaf: {len(node['data']['y1'])} samples")
            print(f"{prefix}  Model 1: {node['m1_pred']:.2f}, Model 2: {node['m2_pred']:.2f}")
            print(f"{prefix}  Agreement: {node['agreement']:.2%}")
        elif node.get("is_diverged", False):
            print(f"{prefix}Diverged Node: {len(node['data']['y1'])} samples")
            print(f"{prefix}  Agreement: {node['agreement']:.2%}")
            print(f"{prefix}  [Model 1 Tree]")
            self.print_m_tree(node["m1_tree"], indent + 2, max_depth)
            print(f"{prefix}  [Model 2 Tree]")
            self.print_m_tree(node["m2_tree"], indent + 2, max_depth)
        elif "feature" in node:
            print(f"{prefix}Split: {node['feature']} <= {node['threshold']:.4f}")
            print(f"{prefix}  Samples: {node['samples']}")
            print(f"{prefix}  Model 1: {node['m1_pred']:.2f}, Model 2: {node['m2_pred']:.2f}")
            print(f"{prefix}  Agreement: {node['agreement']:.2%}")
            self.print_tree(node["left"], indent + 1, max_depth)
            self.print_tree(node["right"], indent + 1, max_depth)
        else:
            print(f"{prefix}Node: {len(node['data']['y1'])} samples")
            
    def visualize(self, max_depth=3):
        """Visualize the tree structure in a compact format."""
        print("Joint Surrogate Tree Visualization")
        print("==================================")
        self.print_tree(max_depth=max_depth)
        
        # Print summary of differences
        differences = self.find_differences(min_diff=0.1)
        print("\nRegions of Disagreement:")
        print("=======================")
        for i, diff in enumerate(differences, 1):
            print(f"{i}. Rule: {diff['rule']}")
            print(f"   Model 1: {diff['m1_pred']:.2f}, Model 2: {diff['m2_pred']:.2f}")
            print(f"   Agreement: {diff['agreement']:.2%}, Samples: {diff['samples']}")
            print()
    
    def visualize_diff_regions(self):
        """Formally display diff regions as per paper definition"""
        regions = self.get_diff_regions()
        print("Formal Difference Regions (R):")
        print("="*50)
        for i, region in enumerate(regions, 1):
            print(f"Region {i}:")
            print(f"Rule: {region['rule']}")
            print(f"M1 prediction: {region['m1_pred']:.2f}")
            print(f"M2 prediction: {region['m2_pred']:.2f}")
            print(f"Samples in region: ~{region['samples']}")
            print("-"*50)


# Example usage
if __name__ == "__main__":
    # Load dataset
    # fix randomness
    random_state = 42

    # load & split
    data = load_breast_cancer()
    datadf = pd.DataFrame(data.data, columns=data.feature_names)
    target = data.target
    x_train, x_test, y_train, y_test = train_test_split(
        datadf, target, train_size=0.7, random_state=random_state
    )

    # sanity checks
    assert x_train.shape[0] == 398
    assert x_test.shape[1] == datadf.shape[1]

    # model1: Decision Tree
    model1 = DecisionTreeClassifier(max_depth=5)
    model1.fit(x_train, y_train)
    tacc = accuracy_score(y_test, model1.predict(x_test))
    assert tacc > 0.90

    # model2: Logistic Regression
    model2 = LogisticRegression(max_iter=1000)
    model2.fit(x_train, y_train)

    # prepare for JST
    X = x_test
    y1_preds = model1.predict(x_test)
    y2_preds = model2.predict(x_test)

    # Train the Joint Surrogate Tree
    jst = JST(max_depth=7, min_samples_split=1)
    jst.fit(X, y1_preds,X, y2_preds)

    # Visualize the tree
    jst.visualize(max_depth=6)
    
    # Print differences
    differences = jst.find_differences(min_diff=0.2)
    print(f"Found {len(differences)} regions with significant model disagreement")