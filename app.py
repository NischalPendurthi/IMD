import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris, load_digits
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import precision_score, recall_score, f1_score
from jst import JST
from imd import parse_and_visualize_tree
import tempfile
import os

# Set page config
st.set_page_config(page_title="Advanced Model Differencing", layout="wide")

# Title
st.title("Advanced Model Differencing with Joint Surrogate Trees")

def preprocess_data(X, y, preprocess_settings):
    """Handle all preprocessing steps with robust type handling"""
    # Make copies to avoid modifying original
    X_processed = X.copy()
    y_processed = y.copy()
    
    # Handle missing values - with type-specific strategies
    if preprocess_settings['handle_missing']:
        # Separate numeric and non-numeric columns
        numeric_cols = X_processed.select_dtypes(include=['number']).columns
        non_numeric_cols = X_processed.select_dtypes(exclude=['number']).columns
        
        # Impute numeric columns with specified strategy
        if len(numeric_cols) > 0:
            num_imputer = SimpleImputer(strategy=preprocess_settings['impute_strategy'])
            X_processed[numeric_cols] = num_imputer.fit_transform(X_processed[numeric_cols])
        
        # Impute non-numeric columns with mode (most frequent)
        if len(non_numeric_cols) > 0:
            cat_imputer = SimpleImputer(strategy='most_frequent')
            X_processed[non_numeric_cols] = cat_imputer.fit_transform(X_processed[non_numeric_cols])
    
    # Encode categorical features
    if preprocess_settings['encode_categorical']:
        for col in X_processed.select_dtypes(include=['object', 'category']).columns:
            if len(X_processed[col].unique()) <= preprocess_settings['max_categories']:
                # Use categorical encoding that preserves NaN as a category if needed
                X_processed[col] = X_processed[col].astype('category').cat.codes
                # Replace -1 (used for NaN) with actual NaN if you want to handle it later
                X_processed[col] = X_processed[col].replace(-1, np.nan)
            else:
                # For high cardinality, consider frequency encoding or drop
                freq_encoding = X_processed[col].value_counts(normalize=True)
                X_processed[col] = X_processed[col].map(freq_encoding)
                X_processed[col] = X_processed[col].replace(np.nan, 0)  # Handle unseen categories
    
    # Encode target if needed
    if y_processed.dtype == 'object':
        y_processed = pd.factorize(y_processed)[0]  # More robust than LabelEncoder
    
    # Feature scaling (only for numeric columns)
    if preprocess_settings['scaling'] != 'none':
        numeric_cols = X_processed.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            if preprocess_settings['scaling'] == 'standard':
                scaler = StandardScaler()
            else:
                scaler = MinMaxScaler()
            X_processed[numeric_cols] = scaler.fit_transform(X_processed[numeric_cols])
    
    # Feature selection (only on numeric data)
    if preprocess_settings['feature_selection']:
        numeric_cols = X_processed.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            selector = SelectKBest(f_classif, k=min(preprocess_settings['k_features'], len(numeric_cols)))
            X_selected = selector.fit_transform(X_processed[numeric_cols], y_processed)
            selected_cols = numeric_cols[selector.get_support()]
            X_processed = pd.DataFrame(X_selected, columns=selected_cols)
    
    return X_processed, y_processed
# After getting predictions from JST
from sklearn.metrics import precision_score, recall_score, f1_score

def evaluate_diff_model(jst, X_test, y1_pred, y2_pred):
    """
    Evaluate the difference model's ability to capture true disagreement regions.
    
    Parameters:
    - jst: Joint Surrogate Tree (must have a `predict_diff(x)` method)
    - X_test: Test features (DataFrame)
    - y1_pred: Model 1's predictions (array-like)
    - y2_pred: Model 2's predictions (array-like)
    
    Returns:
    - Dictionary of metrics: precision, recall, f1, disagreement_rate
    """
    # True disagreements (T_true)
    true_disagreements = (y1_pred != y2_pred)
    
    # Predicted disagreements (T_pred) using JST rules
    pred_disagreements = []
    for _, x in X_test.iterrows():
        pred_disagreements.append(jst.predict_diff(x))
    
    # Convert to binary arrays
    true_disagreements = np.array(true_disagreements).astype(int)
    pred_disagreements = np.array(pred_disagreements).astype(int)
    
    # Handle edge cases (e.g., no true disagreements)
    if np.sum(true_disagreements) == 0:
        return {
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'disagreement_rate': 0.0
        }
    
    # Compute metrics
    metrics = {
        'precision': precision_score(true_disagreements, pred_disagreements, zero_division=0),
        'recall': recall_score(true_disagreements, pred_disagreements, zero_division=0),
        'f1': f1_score(true_disagreements, pred_disagreements, zero_division=0),
        'disagreement_rate': np.mean(true_disagreements)
    }
    
    return metrics

def is_valid_region(rule: str) -> bool:
    """Check if a rule contains logical contradictions."""
    conditions = {}
    for part in rule.split(" AND "):
        part = part.strip()
        if not part:
            continue
        
        # Handle negations (e.g., "NOT x <= 5" becomes "x > 5")
        if part.startswith("NOT "):
            col_op_val = part[4:].split("<=")  # Assumes format "NOT feature <= value"
            if len(col_op_val) != 2:
                continue  # Skip malformed conditions
            col, val = col_op_val
            col = col.strip()
            op = ">"
            val = val.strip()
        else:
            col_op_val = part.split("<=")  # Assumes format "feature <= value"
            if len(col_op_val) != 2:
                continue  # Skip malformed conditions
            col, val = col_op_val
            col = col.strip()
            op = "<="
            val = val.strip()
        
        # Track conditions for each feature
        if col not in conditions:
            conditions[col] = []
        conditions[col].append((op, float(val)))
    
    # Check for contradictions in each feature's conditions
    for col, ops_vals in conditions.items():
        if len(ops_vals) < 2:
            continue  # No possible contradiction
        
        # Extract all thresholds for the feature
        thresholds = []
        for op, val in ops_vals:
            if op == "<=":
                thresholds.append(("upper", val))
            elif op == ">":
                thresholds.append(("lower", val))
        
        # Check for overlaps (e.g., "x <= 5" and "x > 5")
        upper_bounds = [v for typ, v in thresholds if typ == "upper"]
        lower_bounds = [v for typ, v in thresholds if typ == "lower"]
        
        if upper_bounds and lower_bounds:
            min_upper = min(upper_bounds)
            max_lower = max(lower_bounds)
            if max_lower >= min_upper:  # Contradiction exists
                return False
    
    return True  # No contradictions found
# Sidebar for controls
with st.sidebar:
    st.header("Configuration")
    
    # Dataset selection
    dataset_options = {
        "Breast Cancer": load_breast_cancer,
        "Diabetes": load_diabetes,
        "Wine": load_wine,
        "Iris": load_iris,
        "Digits": load_digits
    }
    
    # File uploader
    uploaded_file = st.file_uploader("Upload your own CSV dataset", type=["csv"])
    custom_dataset = None
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            # Auto-convert numeric-looking columns
            df = df.apply(lambda col: pd.to_numeric(col, errors='ignore'))
            
            st.success(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")
            
            # Let user specify target column
            target_col = st.selectbox("Select target column", df.columns)
            
            # Store custom dataset
            custom_dataset = {
                'data': df.drop(target_col, axis=1),
                'target': df[target_col],
                'feature_names': df.drop(target_col, axis=1).columns.tolist()
            }
            
            # Add to dataset options
            dataset_options["Custom CSV"] = lambda: custom_dataset
            st.info(f"Numeric columns: {list(df.select_dtypes(include=['number']).columns)}")
            st.info(f"Categorical columns: {list(df.select_dtypes(exclude=['number']).columns)}")
        except Exception as e:
            st.error(f"Error loading file: {e}")
    
    # Dataset selection dropdown
    selected_dataset = st.selectbox(
        "Select Dataset", 
        list(dataset_options.keys()),
        index=len(dataset_options)-1 if custom_dataset else 0
    )
    
    # Preprocessing options
    st.subheader("Preprocessing Options")
    preprocess_settings = {
        'handle_missing': st.checkbox("Handle missing values", True),
        'impute_strategy': st.selectbox("Imputation strategy", 
                                      ["mean", "median", "most_frequent"]),
        'encode_categorical': st.checkbox("Encode categorical features", True),
        'max_categories': st.slider("Max categories for encoding", 2, 50, 10),
        'scaling': st.selectbox("Feature scaling", 
                              ["none", "standard", "minmax"]),
        'feature_selection': st.checkbox("Enable feature selection", False),
        'k_features': st.slider("Number of features to keep", 1, 50, 10)
    }
    
    # Model selection
    st.subheader("Model Selection")
    model_options = {
        "Decision Tree": DecisionTreeClassifier,
        "Random Forest": RandomForestClassifier,
        "Logistic Regression": LogisticRegression,
        "Gradient Boosting": GradientBoostingClassifier,
        "Naive Bayes": GaussianNB,
        "K-Nearest Neighbors": KNeighborsClassifier,
        "MLP": MLPClassifier
    }
    col1, col2 = st.columns(2)
    with col1:
        model1_name = st.selectbox("Model 1", list(model_options.keys()))
    with col2:
        model2_name = st.selectbox("Model 2", list(model_options.keys()))
    
    # Model parameters
    st.subheader("Model Parameters")
    max_depth = st.slider("Max JST Depth", 3, 10, 6)
    test_size = st.slider("Test size ratio", 0.1, 0.5, 0.3, 0.05)
    random_state = st.number_input("Random state", 0, 100, 42)
    
    # Run button
    run_analysis = st.button("Run Analysis")

# Main content area
if run_analysis:
    st.header(f"Comparing {model1_name} vs {model2_name} on {selected_dataset}")
    
    # Load dataset
    data_loader = dataset_options[selected_dataset]
    data = data_loader()
    
    if isinstance(data, tuple):
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = data.target
    else:
        X = pd.DataFrame(data['data'], columns=data['feature_names'])
        y = data['target']
    
    # Preprocessing
    with st.spinner("Preprocessing data..."):
        X_processed, y_processed = preprocess_data(X, y, preprocess_settings)
        
        # Convert to binary classification if needed
        if len(np.unique(y_processed)) > 2:
            y_binary = (y_processed > np.median(y_processed)).astype(int)
            st.warning(f"Multiclass target converted to binary (threshold: {np.median(y_processed):.2f})")
        else:
            y_binary = y_processed
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_binary, 
        test_size=test_size, 
        random_state=random_state
    )
    
    # Initialize models
    Model1 = model_options[model1_name]
    Model2 = model_options[model2_name]
    
    # Special handling for some models
    model1_params = {'random_state': random_state}
    model2_params = {'random_state': random_state}
    
    if model1_name == "Logistic Regression":
        model1_params['max_iter'] = 1000
    if model2_name == "Logistic Regression":
        model2_params['max_iter'] = 1000
    
    if model1_name == "MLP":
        model1_params.update({'max_iter': 1000, 'hidden_layer_sizes': (50,)})
    if model2_name == "MLP":
        model2_params.update({'max_iter': 1000, 'hidden_layer_sizes': (50,)})
    
    if model1_name == "K-Nearest Neighbors":
        model1_params={
            'n_neighbors': 5,      # Number of neighbors (default=5)
            'weights': 'uniform',   # 'uniform' or 'distance'-based weighting
            'metric': 'minkowski', # Distance metric (e.g., 'euclidean', 'manhattan')
            'p': 2                 # Power parameter for Minkowski metric (p=2 → Euclidean)
        }
    if model2_name == "K-Nearest Neighbors":
        model2_params={
            'n_neighbors': 5,
            'weights': 'uniform',
            'metric': 'minkowski',
            'p': 2
        }
        
    # Train models
    with st.spinner(f"Training {model1_name}..."):
        model1 = Model1(**model1_params)
        model1.fit(X_train, y_train)
        m1_train_acc = accuracy_score(y_train, model1.predict(X_train))
        m1_test_acc = accuracy_score(y_test, model1.predict(X_test))
    
    with st.spinner(f"Training {model2_name}..."):
        model2 = Model2(**model2_params)
        model2.fit(X_train, y_train)
        m2_train_acc = accuracy_score(y_train, model2.predict(X_train))
        m2_test_acc = accuracy_score(y_test, model2.predict(X_test))
    
    # Get predictions
    y1_pred = model1.predict(X_test)
    y2_pred = model2.predict(X_test)
    
    # Calculate disagreement
    disagreement = np.mean(y1_pred != y2_pred)
    
    # Display model performance
    st.subheader("Model Performance")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(f"{model1_name} Train Accuracy", f"{m1_train_acc:.2%}")
        st.metric(f"{model1_name} Test Accuracy", f"{m1_test_acc:.2%}")
    with col2:
        st.metric(f"{model2_name} Train Accuracy", f"{m2_train_acc:.2%}")
        st.metric(f"{model2_name} Test Accuracy", f"{m2_test_acc:.2%}")
    with col3:
        st.metric("Disagreement Rate", f"{disagreement:.2%}")
    
    # Build JST
    with st.spinner("Building Joint Surrogate Tree..."):
        jst = JST(max_depth=max_depth)
        jst.fit(X_test, y1_pred, X_test, y2_pred)
        
        # Generate tree visualization text
        tree_text = []
        def capture_print(*args, **kwargs):
            tree_text.append(" ".join(str(arg) for arg in args))
        
        import builtins
        original_print = builtins.print
        builtins.print = capture_print
        
        jst.print_tree(max_depth=max_depth)
        builtins.print = original_print
        
        tree_text = "\n".join(tree_text)
        
        # Visualize with graphviz
        # print(tree_text)
        dot = parse_and_visualize_tree(tree_text)
        
        # Save to temp file and display
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            dot.render(tmp.name, format='png', cleanup=True)
            st.image(tmp.name + ".png", use_column_width=True)
            os.unlink(tmp.name + ".png")
    
    # Prediction quality
    with st.spinner("Evaluating difference model..."):
        diff_metrics = evaluate_diff_model(jst, X_test, y1_pred, y2_pred)

    st.subheader("Difference Model Evaluation")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Precision", f"{diff_metrics['precision']:.2%}")
    with col2:
        st.metric("Recall", f"{diff_metrics['recall']:.2%}")
    with col3:
        st.metric("F1 Score", f"{diff_metrics['f1']:.2%}")
    with col4:
        st.metric("Disagreement Rate", f"{diff_metrics['disagreement_rate']:.2%}")
    
    st.subheader("Formal Difference Regions")
    regions = jst.get_diff_regions()
    valid_regions = [r for r in regions if is_valid_region(r['rule'])]
    total=0
    if valid_regions:
        for i, region in enumerate(regions, 1):
            # Show sample data points
            try:
                rule_conditions = region['rule'].split(" AND ")
                mask = pd.Series(True, index=X_test.index)
                
                for condition in rule_conditions:
                    if condition.startswith("Model"):
                        continue
                    condition = condition.strip()
                    if condition.startswith("NOT "):
                        condition = condition[4:]  # Remove NOT
                        col, val = condition.split('<=')
                        mask &= (X_test[col.strip()] > float(val.strip()))
                        
                    else:
                        col, val = condition.split('<=')
                        mask &= (X_test[col.strip()] <= float(val.strip()))
                
            except Exception as e:
                st.warning(f"Could not display samples due to: {str(e)}")
            if X_test[mask].empty:
                continue
            
            with st.expander(f"Region {i}"):
                # Rule display with better formatting
                st.write("**Rule:**")
                seen_rules = set()
                rule_parts = region['rule'].split(" AND ")
                for part in rule_parts:
                    part = part.strip()
                    # Skip if duplicate or a model label
                    if part in seen_rules or part.lower().startswith("model"):
                        continue
                    
                    seen_rules.add(part)
                    st.write(f"- {part}")
                
                # Model predictions
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Model 1 Prediction", f"{region['m1_pred']:.2f}")
                with col2:
                    st.metric("Model 2 Prediction", f"{region['m2_pred']:.2f}")
                
                st.write(f"**Samples in region:** ~{len(X_test[mask])}")
                
                st.write("**Sample data points:**")
                st.dataframe(X_test[mask])
                
                st.divider()
            total+=1
    else:
        st.info("No formal difference regions found between the models")
    
    # Display total number of regions found
    st.subheader("Total Difference Regions")
    st.metric("Total Regions", total)
    # Show feature importance if available
    if hasattr(model1, 'feature_importances_') and hasattr(model2, 'feature_importances_'):
        st.subheader("Feature Importance Comparison")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**{model1_name} Feature Importance**")
            fi1 = pd.DataFrame({
                'Feature': X_train.columns,
                'Importance': model1.feature_importances_
            }).sort_values('Importance', ascending=False)
            st.dataframe(fi1.head(10))
        
        with col2:
            st.write(f"**{model2_name} Feature Importance**")
            fi2 = pd.DataFrame({
                'Feature': X_train.columns,
                'Importance': model2.feature_importances_
            }).sort_values('Importance', ascending=False)
            st.dataframe(fi2.head(10))
    
    # Show data sample
    st.subheader("Processed Data Sample")
    st.write("**Features:**")
    st.dataframe(X_test.head())
    st.write("**Target distribution:**")
    st.bar_chart(pd.Series(y_binary).value_counts())
    

# Add documentation
st.sidebar.markdown("""
### About This Demo
This interactive dashboard demonstrates Interpretable Model Differencing (IMD) using Joint Surrogate Trees (JST).

**Key Features:**
- Comprehensive data preprocessing
- Custom dataset upload
- Model comparison with performance metrics
- Visual explanation of model differences

**How to use:**
1. Select/upload a dataset
2. Configure preprocessing
3. Choose two models to compare
4. Adjust analysis parameters
5. Click "Run Analysis"
""")