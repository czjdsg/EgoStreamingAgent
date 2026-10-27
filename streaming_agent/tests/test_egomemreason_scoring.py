import unittest
from streaming_agent.egomemreason_scoring import canonical_letter


class SubmissionTests(unittest.TestCase):
    def test_only_unambiguous_delivered_option_is_normalized(self):
        options={'A':'one','E':'five','J':'ten'}
        self.assertEqual(canonical_letter('E.',options),'E')
        self.assertEqual(canonical_letter(' j ',options),'J')
        for raw in ['', 'A or E', 'E. because...', 'E\nE', 'B', '11', 'J K']:
            self.assertIsNone(canonical_letter(raw,options),raw)


if __name__=='__main__':
    unittest.main()
