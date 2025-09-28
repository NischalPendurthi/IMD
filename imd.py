import graphviz
import re
from collections import defaultdict

def parse_and_visualize_tree(text):
    """Parse tree text and create visualization with proper connectivity."""
    # Create a new directed graph
    dot = graphviz.Digraph(comment='Decision Tree Comparison', 
                        format='png',
                        node_attr={'fontsize': '10', 'fontname': 'Arial'})
    
    # Set graph attributes for better layout
    dot.attr(rankdir='TB', size='14,14', dpi='300', nodesep='0.5')
    
    # Track nodes by ID and by indentation level
    nodes = {}
    level_to_nodes = defaultdict(list)
    parent_map = {}
    
    split_child_count = defaultdict(int)  # NEW: Track child count for split edge labeling

    # Node counter
    counter = 0
    
    # Parse the text line by line to extract node structure
    lines = text.strip().split('\n')
    current_indent = 0
    indentation_stack = []
    parent_stack = []
    indent_to_depth = {}
    last_node_id = None
    
    for i, line in enumerate(lines):
        if not line.strip():
            continue
            
        # Calculate indentation
        indent = len(line) - len(line.lstrip())
        line_text = line.strip()
        
        # Determine depth based on indentation
        if indent not in indent_to_depth:
            if not indent_to_depth:
                indent_to_depth[indent] = 0
            else:
                prev_indents = sorted(indent_to_depth.keys())
                if indent > max(prev_indents):
                    indent_to_depth[indent] = indent_to_depth[max(prev_indents)] + 1
                else:
                    for prev_indent in reversed(prev_indents):
                        if indent > prev_indent:
                            indent_to_depth[indent] = indent_to_depth[prev_indent] + 1
                            break
        
        depth = indent_to_depth.get(indent, 0)
        
        # Track parent nodes
        while indentation_stack and indent <= indentation_stack[-1]:
            indentation_stack.pop()
            parent_stack.pop()
        
        # Create node ID
        counter += 1
        node_id = f"n{counter}"
        
        # Process different line types
        node_created = False
        node_color = "#d8d8d8"  # Default gray
        node_shape = "ellipse"
        
        # Default node text is the line itself
        node_text = line_text[:60]  # Limit length for display
        
        # Extract various node properties
        if 'Split:' in line_text:
            node_shape = "ellipse"
            node_color = "#a0e0a0"  # Light green for split nodes
            node_created = True
            
        elif 'Leaf:' in line_text:
            node_shape = "box"
            node_color = "#a0c0ff"  # Light blue for leaf nodes
            node_created = True
            
        elif 'Diverged Node:' in line_text:
            node_shape = "diamond"
            node_color = "#e0e0a0"  # Light yellow for diverged nodes
            node_created = True
            
        elif 'Pure leaf' in line_text:
            # Additional info for an existing node
            if last_node_id:
                if 'Prediction:' in nodes[last_node_id]['label']:
                    pred_match = re.search(r'Prediction: ([\d.]+)', nodes[last_node_id]['label'])
                    if pred_match:
                        pred = float(pred_match.group(1))
                        if pred >= 0.9:
                            node_color = "#60d060"  # Strong green
                        elif pred <= 0.1:
                            node_color = "#d06060"  # Strong red
                        dot.node(last_node_id, nodes[last_node_id]['label'], 
                                shape=nodes[last_node_id]['shape'],
                                style="filled,rounded", 
                                fillcolor=node_color)
            continue
            
        elif 'Impure leaf' in line_text:
            # Additional info for leaf
            if last_node_id:
                dot.node(last_node_id, nodes[last_node_id]['label'], 
                        shape=nodes[last_node_id]['shape'],
                        style="filled,rounded", 
                        fillcolor="#d0d0d0")
            continue
        
            
        elif 'Model' in line_text and 'Tree' in line_text:
            # Model tree marker
            node_color = "#f0f0f0"
            node_created = True
            
        # Don't create nodes for metadata lines that add info to previous nodes
        if ('Samples:' in line_text or 'Agreement:' in line_text or 
            'Model 1:' in line_text or 'Model 2:' in line_text):
            node_created = False
        
        
        # Create the node if needed
        if node_created:
            # Process the next few lines to include metadata in node label
            node_label = line_text
            metadata_lines = []
            for j in range(i+1, min(i+5, len(lines))):
                next_line = lines[j].strip()
                next_indent = len(lines[j]) - len(lines[j].lstrip())
                
                # Only include metadata with same indentation or metadata markers
                if (next_indent == indent or 
                    any(marker in next_line for marker in 
                       ['Samples:', 'Agreement:', 'Model 1:', 'Model 2:', 'Prediction:'])):
                    metadata_lines.append(next_line)
                else:
                    break
            
            if metadata_lines:
                node_label += "\n" + "\n".join(metadata_lines)
            
            # Create node
            dot.node(node_id, node_label, shape=node_shape, style="filled,rounded", 
                    fillcolor=node_color)
            
            # Store node in tracking structures
            nodes[node_id] = {
                'label': node_label,
                'depth': depth,
                'indent': indent,
                'shape': node_shape
            }
            level_to_nodes[depth].append(node_id)
            last_node_id = node_id
            
            # Connect to parent if any
            if parent_stack:
                parent_id = parent_stack[-1]
                
                edge_label = ""
                if 'Split:' in nodes[parent_id]['label']:
                    # Count how many children this split node has added
                    count = split_child_count[parent_id]
                    # print(f'Count is {count}')
                    edge_label = "≤" if count == 0 else ">"
                    split_child_count[parent_id] += 1

                dot.edge(parent_id, node_id, label=edge_label)

                if parent_id not in parent_map:
                    parent_map[parent_id] = []
                parent_map[parent_id].append(node_id)
            
            # Update stacks for next iteration
            indentation_stack.append(indent)
            parent_stack.append(node_id)
    
    # Create rank constraints for better layout
    for depth, node_ids in level_to_nodes.items():
        if len(node_ids) > 1:
            with dot.subgraph() as s:
                s.attr(rank='same')
                for node_id in node_ids:
                    s.node(node_id)
    
    return dot

def visualize_example_tree():
    tree_text = """Split: worst radius <= 14.9200
  Samples: 171
  Model 1: 0.63, Model 2: 0.64
  Agreement: 95.91%
  Diverged Node: 86 samples
    Agreement: 97.67%
    [Model 1 Tree]
      Split: mean compactness <= 0.1136
        Samples: 86
        Prediction: 0.98
        Leaf: 76 samples
          Prediction: 1.00
          Pure leaf
        Split: worst fractal dimension <= 0.0915
          Samples: 10
          Prediction: 0.80
          Split: texture error <= 0.9319
            Samples: 3
            Prediction: 0.33
            Leaf: 1 samples
              Prediction: 1.00
              Pure leaf
            Leaf: 2 samples
              Prediction: 0.00
              Pure leaf
          Leaf: 7 samples
            Prediction: 1.00
            Pure leaf
    [Model 2 Tree]
      Leaf: 86 samples
        Prediction: 1.00
        Pure leaf
  Split: worst radius <= 16.3400
    Samples: 85
    Model 1: 0.28, Model 2: 0.27
    Agreement: 94.12%
    Split: mean compactness <= 0.1226
      Samples: 22
      Model 1: 0.82, Model 2: 0.82
      Agreement: 90.91%
      Diverged Node: 16 samples
        Agreement: 93.75%
        [Model 1 Tree]
          Leaf: 16 samples
            Prediction: 1.00
            Pure leaf
        [Model 2 Tree]
          Split: mean texture <= 27.4200
            Samples: 16
            Prediction: 0.94
            Leaf: 15 samples
              Prediction: 1.00
              Pure leaf
            Leaf: 1 samples
              Prediction: 0.00
              Pure leaf
      Diverged Node: 6 samples
        Agreement: 83.33%
        [Model 1 Tree]
          Split: mean texture <= 17.7950
            Samples: 6
            Prediction: 0.33
            Leaf: 2 samples
              Prediction: 1.00
              Pure leaf
            Leaf: 4 samples
              Prediction: 0.00
              Pure leaf
        [Model 2 Tree]
          Split: mean compactness <= 0.1605
            Samples: 6
            Prediction: 0.50
            Leaf: 3 samples
              Prediction: 1.00
              Pure leaf
            Leaf: 3 samples
              Prediction: 0.00
              Pure leaf
    Split: mean concavity <= 0.0991
      Samples: 63
      Model 1: 0.10, Model 2: 0.08
      Agreement: 95.24%
      Diverged Node: 16 samples
        Agreement: 81.25%
        [Model 1 Tree]
          Split: mean concave points <= 0.0321
            Samples: 16
            Prediction: 0.38
            Leaf: 4 samples
              Prediction: 1.00
              Pure leaf
            Leaf: 12 samples
              Prediction: 0.17
              Impure leaf
        [Model 2 Tree]
          Split: perimeter error <= 2.3550
            Samples: 16
            Prediction: 0.31
            Leaf: 7 samples
              Prediction: 0.71
              Impure leaf
            Leaf: 9 samples
              Prediction: 0.00
              Pure leaf
      Leaf: 47 samples
        Model 1: 0.00, Model 2: 0.00
        Agreement: 100.00%

"""
    
    # Create the visualization
    dot = parse_and_visualize_tree(tree_text)
    
    # Set additional layout options for better results
    dot.attr(overlap='false')
    dot.attr(splines='true')
    
    # Render the graph
    output_file = dot.render('enhanced_decision_tree2', view=True)
    print(f"Enhanced visualization saved to: {output_file}")

if __name__ == "__main__":
    visualize_example_tree()