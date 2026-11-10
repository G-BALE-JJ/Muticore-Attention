import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from real_check import ramulator_commands


class EvidenceTests(unittest.TestCase):
    def test_read_timestamps_are_not_command_counts(self):
        rows=ramulator_commands('RAMULATOR2_COMMAND_SUMMARY node=3 channel=2 cycles=999 '
                                'rd=7 wr=5 first_rd=42 last_rd=900 read_window=859\n'
                                'RAMULATOR2_BACKEND_SUMMARY node=3 read_count=7\n')
        self.assertEqual(rows,[dict(node=3,channel=2,rd=7,wr=5)])

if __name__=='__main__':unittest.main()
