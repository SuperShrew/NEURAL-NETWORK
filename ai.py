import numpy as np
import time

class network:
    def __init__(self, size, bias):
        self.n = np.zeros((size), dtype=float)
        self.b = bias # NEW BIAS: 60
    
    # ... (run method and test_all_combinations method as previously defined) ...
    # Re-executing the core logic with b=60:

    def run(self, num):
        total = np.dot(num.T, self.n)[0][0] 
        # Classification Rule: Total > 60 -> True (value <= 100)
        if total > self.b:
            return True
        else:
            return False

    def test_all_combinations(self):
        correct_predictions = 0
        failures = []
        total_inputs = 256
        
        def dec_to_bin_array(dec_num):
            binary_str = format(dec_num, '08b')
            return np.array([int(bit) for bit in binary_str]).reshape(-1, 1)

        print(f"\n--- Running Exhaustive Test (0 to 255) with Bias b={self.b} ---")
        
        for dec_value in range(total_inputs):
            input_vector = dec_to_bin_array(dec_value)
            expected = dec_value <= 100 
            prediction = self.run(input_vector)
            
            if prediction == expected:
                correct_predictions += 1
            else:
                weighted_sum = np.dot(input_vector.T, self.n)[0][0]
                failures.append({
                    "decimal": dec_value,
                    "binary": input_vector.flatten().tolist(),
                    "predicted": prediction,
                    "expected": expected,
                    "weighted_sum": weighted_sum
                })

        accuracy = (correct_predictions / total_inputs) * 100
        return accuracy, failures

# SETUP AND TEST EXECUTION
lto = network(8, 128) # BIAS CHANGED TO 60
learned_weights = np.array([[-101.5], [26.8], [25.2], [49.2], [41.5], [53.5], [51.8], [38.7]], dtype=int)
lto.n = learned_weights 

print(f"Network initialized with Bias (b): {lto.b}")
print(f"Learned Weights (W):\n{lto.n.flatten()}")

accuracy, failures = lto.test_all_combinations()

# Display Results
print("\n" + "="*50)
print(f"🎯 Exhaustive Accuracy with b={lto.b}: {accuracy:.2f}%")
print(f"❌ Total Failures: {len(failures)} out of 256")
print("="*50)

if failures:
    print("\n--- Details of Failures ---")
    # Limiting the output to the first 5 failures for brevity
    for i, fail in enumerate(failures):
        if i >= 30:
            print(f"... and {len(failures) - i} more failures not shown.")
            break
        
        bin_str = ''.join(map(str, fail['binary'])) 
        failure_type = "Positive (Value <= 100)" if fail['expected'] else "Negative (Value > 100)"
        
        print(f"DEC: {fail['decimal']:3d} | BIN: {bin_str} | Sum: {fail['weighted_sum']:5d} | Expected: {fail['expected']} ({failure_type}) | Predicted: {fail['predicted']}")
else:
    print("The network achieved 100% accuracy on all 256 possible inputs!")