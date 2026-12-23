"""Tests for HLA FASTA mapping canonical allele selection."""

import tempfile
import unittest
from pathlib import Path

from grip_models.data import create_hla_mapping


class HlaMappingTests(unittest.TestCase):
    def test_skips_expression_variants_and_preserves_canonical_full_length_allele(self):
        fasta = "\n".join(
            [
                ">HLA:HLA00001 A*02:01:01:01 20 bp",
                "MAVMAPRTLVLLLSGALALT",
                ">HLA:HLA00002 A*02:01:01:02L 20 bp",
                "AAAAAAAAAAAAAAAAAAAA",
                ">HLA:HLA00003 A*02:01:01:03N 25 bp",
                "CCCCCCCCCCCCCCCCCCCCCCCCC",
                ">HLA:HLA00004 A*02:01:02 10 bp",
                "DDDDDDDDDD",
                ">HLA:HLA00005 A*24:02:01:01 12 bp",
                "EFGHIKLMNPQR",
                ">HLA:HLA00006 A*24:02:01:02 12 bp",
                "STVWYARNDCQE",
            ]
        )
        with tempfile.TemporaryDirectory(prefix="grip-hla-") as directory:
            fasta_path = Path(directory) / "hla_prot.fasta"
            cache_path = Path(directory) / "hla_mapping.csv"
            fasta_path.write_text(fasta, encoding="utf-8")

            mapping = create_hla_mapping(str(fasta_path), str(cache_path))
            self.assertEqual(mapping["HLA-A*02:01"], "MAVMAPRTLVLLLSGALALT")
            self.assertEqual(mapping["A*02:01"], "MAVMAPRTLVLLLSGALALT")
            self.assertEqual(mapping["HLA-A*24:02"], "EFGHIKLMNPQR")

            # Second call reads from the generated CSV cache.
            cached = create_hla_mapping(str(fasta_path), str(cache_path))
            self.assertEqual(cached["HLA-A*02:01"], "MAVMAPRTLVLLLSGALALT")


if __name__ == "__main__":
    unittest.main()
