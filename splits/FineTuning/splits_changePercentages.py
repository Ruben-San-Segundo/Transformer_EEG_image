import torch
import random

# 1. Set a seed just for the random dropping process (good habit!)
random.seed(42)

# 2. Load your EXISTING 80/20 split file
my_data = torch.load('splits_fineTuning_subject23456.pth')

# Extract the old lists
old_train = my_data['splits'][0]['train']
old_val   = my_data['splits'][0]['val']
test_set  = my_data['splits'][0]['test']  # We will NOT touch this!

# 3. Calculate how many items to keep 
# =============================================================================
# 70/20 case: 70 / 80 = 0.875
# 60/20 case: 60 / 80 = 0.75 
# 50/20 case: 50 / 80 = 0.625
# 40/20 case: 40 / 80 = 0.5 
# 30/20 case: 30 / 80 = 0.375
# 20/20 case: 20 / 80 = 0.25
# 10/20 case: 10 / 80 = 0.125
# =============================================================================
new_train_size = int(len(old_train) * 0.875)
new_val_size   = int(len(old_val) * 0.875)

# 4. Randomly sample the items to keep
# random.sample picks non-repeating elements, ensuring no duplicates
new_train = random.sample(old_train, new_train_size)
new_val   = random.sample(old_val, new_val_size)

# 5. Create the new dictionary structure
new_data = {
    'splits': [
        {
            'train': new_train,
            'val': new_val,
            'test': test_set  # Exact same test set as before!
        }
    ]
}

# 6. Save the new file
new_file_path = 'splits_fineTuning_subject23456_70percent.pth'
torch.save(new_data, new_file_path)

# Print a summary to verify the math
print("Conversion Complete!")
print(f"OLD Split -> Train: {len(old_train)}, Val: {len(old_val)}, Test: {len(test_set)}")
print(f"NEW Split -> Train: {len(new_train)}, Val: {len(new_val)}, Test: {len(test_set)}")