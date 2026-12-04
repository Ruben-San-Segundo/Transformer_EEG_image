import random
import torch

my_data = {
    'splits': [
        {'train': [], 'val':[], 'test': []}
    ]
}
long_subj = 1985

# long_subject = {1:1985, 2:1996, 3:1996, 4:1996, 5:1996, 6:1996}

indices = random.sample(range(1985), 1985)

# =============================================================================
# TRAINING 
#   subject 1 -------> 1332 (67,10 %)
#   other subjects --> 1339 (67,08 %)
# VALIDATION --> 16,02 %
#   subject 1 -------> 318 (16,02 %)
#   other subjects --> 329 (16,48 %)
# TEST --------> 16,88 %
#   subject 1 -------> 335 (16,88 %)
#   other subjects --> 328 (16,43 %)
# =============================================================================

# =============================================================================
# For FINE TUNING:
# 
# TRAINING 
#   subject 1 -------> 1270 (64 %)
#   other subjects --> 1277 (64 %)
# VALIDATION 
#   subject 1 -------> 317 (16 %)
#   other subjects --> 319 (16 %)
# TEST
#   subject 1 -------> 398 (20 %)
#   other subjects --> 400 (20 %)
# =============================================================================

for x in range(1270):
    my_data['splits'][0]['train'].append(indices[x])
for x in range(1270, 1587):
    my_data['splits'][0]['val'].append(indices[x])
for x in range(1587, 1985):
    my_data['splits'][0]['test'].append(indices[x])

#Save data
torch.save(my_data, 'splits_version2_fineTuning_subject1.pth')
print("done")