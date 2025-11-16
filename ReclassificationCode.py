import csv
from collections import Counter
import pandas as pd


class GraphAdjacencyProcessor:
    """Graph adjacency matrix processing toolkit"""

    def __init__(self, input_file):
        self.input_file = input_file
        self.data = self._load_data()

    def _load_data(self):
        """Load CSV file"""
        with open(self.input_file, 'r', encoding='utf-8') as f:
            return list(csv.reader(f))

    def _write_data(self, output_file, data):
        """Write data to CSV file"""
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerows(data)

    def _transform_nodes(self, data, source_col, target_col, id_col, class_col):
        """Transform node IDs to class labels"""
        id_to_class = {row[id_col]: row[class_col]
                       for row in data if len(row) > max(id_col, class_col)}

        for row in data:
            if len(row) > max(source_col, target_col):
                row[source_col] = id_to_class.get(row[source_col], row[source_col])
                row[target_col] = id_to_class.get(row[target_col], row[target_col])

        return data

    def _count_edges(self, data, source_col=0, target_col=1):
        """Count edge combinations"""
        combinations = [f"{row[source_col]}-{row[target_col]}"
                        for row in data if len(row) > max(source_col, target_col)]
        return Counter(combinations)

    def _build_second_order(self, data):
        """Build second-order adjacency connections"""
        results = {}
        start_idx = 1 if data and not data[0][0].isdigit() else 0

        for i in range(start_idx, len(data)):
            for j in range(start_idx, len(data)):
                if (len(data[i]) > 1 and len(data[j]) > 1 and
                        data[i][1] == data[j][1]):
                    try:
                        key = f"{int(data[i][0])}-{int(data[j][3])}"
                        results[key] = results.get(key, 0) + 1
                    except (ValueError, IndexError):
                        continue

        return results

    def _replace_pairs(self, data, replacements):
        """Replace specific node pairs"""
        df = pd.DataFrame(data[1:], columns=data[0]) if not data[0][0].isdigit() else pd.DataFrame(data)
        cols = df.columns[:2]

        for old_a, old_b, new_a, new_b in replacements:
            df.loc[(df[cols[0]] == old_a) & (df[cols[1]] == old_b),
                   [cols[0], cols[1]]] = [new_a, new_b]

        return df.values.tolist()

    def _deduplicate(self, data, key_col=0):
        """Remove duplicate nodes"""
        seen = set()
        unique = []
        for row in data:
            if row and row[key_col] not in seen:
                seen.add(row[key_col])
                unique.append(row)
        return unique

    def _find_missing(self, data, node_col=0):
        """Find missing node IDs"""
        numbers = [int(row[node_col]) for row in data
                   if row and row[node_col].isdigit()]

        if not numbers:
            return []

        numbers.sort()
        return [i for i in range(numbers[0], numbers[-1] + 1) if i not in numbers]

    def _supplement_nodes(self, data, reference_data):
        """Supplement missing nodes from reference data"""
        primary_ids = {int(row[0]) for row in data if row and row[0].isdigit()}
        ref_dict = {int(row[0]): row for row in reference_data if row and row[0].isdigit()}

        if not primary_ids:
            return data

        missing = [i for i in range(min(primary_ids), max(primary_ids) + 1)
                   if i not in primary_ids]

        all_data = data.copy()
        for mid in missing:
            if mid in ref_dict:
                all_data.append(ref_dict[mid])

        all_data.sort(key=lambda x: int(x[0]) if x and x[0].isdigit() else float('inf'))
        return all_data

    def process(self, output_file, mode='first_order', **kwargs):
        """
        Process input file and generate output file

        Args:
            output_file: output CSV file path
            mode: processing mode
                - 'first_order': first-order adjacency matrix
                - 'second_order': second-order adjacency matrix
                - 'replace': replace node pairs
                - 'deduplicate': remove duplicates
                - 'supplement': supplement missing nodes
                - 'complete': full pipeline
            **kwargs: additional parameters for each mode
        """
        result_data = self.data.copy()
        stats = {}

        if mode == 'first_order':
            result_data = self._transform_nodes(result_data, 0, 1, 3, 4)
            stats['edge_counts'] = self._count_edges(result_data)
            print(f"First-order processing: {len(stats['edge_counts'])} unique edges")

        elif mode == 'second_order':
            result_data = self._transform_nodes(result_data, 0, 3, 5, 6)
            stats['connections'] = self._build_second_order(result_data)
            print(f"Second-order processing: {len(stats['connections'])} connections")

        elif mode == 'replace':
            replacements = kwargs.get('replacements', [])
            result_data = self._replace_pairs(result_data, replacements)
            print(f"Replaced {len(replacements)} node pair rules")

        elif mode == 'deduplicate':
            key_col = kwargs.get('key_col', 0)
            original_count = len(result_data)
            result_data = self._deduplicate(result_data, key_col)
            print(f"Removed {original_count - len(result_data)} duplicates")

        elif mode == 'supplement':
            reference_file = kwargs.get('reference_file')
            if not reference_file:
                raise ValueError("reference_file required for supplement mode")
            with open(reference_file, 'r', encoding='utf-8') as f:
                reference_data = list(csv.reader(f))
            missing = self._find_missing(result_data)
            result_data = self._supplement_nodes(result_data, reference_data)
            print(f"Supplemented {len(missing)} missing nodes")

        elif mode == 'complete':
            print("Running complete pipeline...")

            result_data = self._transform_nodes(result_data, 0, 1, 3, 4)
            stats['first_order_edges'] = self._count_edges(result_data)
            print(f"  Step 1: First-order - {len(stats['first_order_edges'])} edges")

            result_data = self._transform_nodes(result_data, 0, 3, 5, 6)
            stats['second_order_connections'] = self._build_second_order(result_data)
            print(f"  Step 2: Second-order - {len(stats['second_order_connections'])} connections")

            if kwargs.get('replacements'):
                result_data = self._replace_pairs(result_data, kwargs['replacements'])
                print(f"  Step 3: Replaced node pairs")

            original_count = len(result_data)
            result_data = self._deduplicate(result_data)
            print(f"  Step 4: Removed {original_count - len(result_data)} duplicates")

            if kwargs.get('reference_file'):
                with open(kwargs['reference_file'], 'r', encoding='utf-8') as f:
                    reference_data = list(csv.reader(f))
                missing = self._find_missing(result_data)
                result_data = self._supplement_nodes(result_data, reference_data)
                print(f"  Step 5: Supplemented {len(missing)} missing nodes")

        else:
            raise ValueError(f"Unknown mode: {mode}")

        self._write_data(output_file, result_data)
        print(f"Output saved to: {output_file}")

        return stats


if __name__ == "__main__":
    # Example 1: First-order adjacency matrix
    processor = GraphAdjacencyProcessor('input.csv')
    processor.process('output.csv', mode='first_order')
