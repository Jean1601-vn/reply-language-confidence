# Data sources and changes

`cau_hoi.csv` contains questions from Global-MMLU (CohereLabs, Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0), Vietnamese and English versions.

Changes: 14,042 pairs were filtered to 704; columns were renamed; an item number, a pilot or main label, the display order and an audit flag were added. The question texts were not edited beyond trimming spaces.

The audit flag (`kiem_dap_an`) and the removal of 20 flagged items use the error labels of MMLU-Redux 2.0 (edinburgh-dawg, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).
