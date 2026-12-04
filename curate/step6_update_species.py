import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SCAN  # noqa: E402

import csv
import os

SPECIES_CSV = os.path.join(SCAN, "species_master.csv")
OUTPUT_CSV = os.path.join(SCAN, "species_master_final.csv")

# 要排除的物种编码
EXCLUDE_CODES = {"506"}

def main():
    rows = []
    with open(SPECIES_CSV, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            if row["species_code"] in EXCLUDE_CODES:
                print(f"排除: {row['species_code']} {row['chinese_name']}")
                continue
            rows.append(row)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n最终物种数: {len(rows)}")
    print(f"输出: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()