# Data

Raw data is not stored in this repo (it is over 40GB). To recreate it:

1. Download the Home and Kitchen files from Amazon Reviews 2023 (McAuley Lab, UC San Diego):
   - Project page: https://amazon-reviews-2023.github.io/
   - Hugging Face: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
   - Files: `Home_and_Kitchen.jsonl.gz` (reviews) and `meta_Home_and_Kitchen.jsonl.gz` (product metadata)
2. Run `src/data/clean_job.py` (see `src/data/README.md`).

Size of the Home and Kitchen category (counted from the downloaded files):
- 67,409,944 reviews
- 3,735,584 products

Product types used (set in `config.json`):

| Product type | Products | Reviews |
| --- | --- | --- |
| Vacuums | 12,728 | 1,130,233 |
| Coffee Makers | 8,547 | 890,318 |
| Blenders | 5,487 | 367,586 |

Shared samples (`dev_sample`, `label_pool`) are kept in the team Google Drive, not in Git.
