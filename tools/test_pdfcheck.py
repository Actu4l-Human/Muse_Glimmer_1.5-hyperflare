import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import client
import pdfcheck


class PdfCheckTest(unittest.TestCase):
    def test_retrieves_complete_code_values_regardless_of_format(self):
        for text, expected in (
            ('| CODE |\n| --- |\n| AMBER-41 |\n| BIRCH-42 |', client.PASS),
            ('CODE amber-41; CODE BIRCH-42', client.PASS),
            ('CODE AMBER-41; BIRCH-420', client.FAIL),
            ('CODE AMBER-41; NOT-BIRCH-42', client.FAIL),
        ):
            with self.subTest(text=text):
                response = SimpleNamespace(content=text, prompt_tokens=3835, finish_reason='stop')
                with (patch.object(pdfcheck.sys, 'argv', ['pdfcheck.py', '--gateway']),
                      patch.object(client, 'API_URL', 'http://127.0.0.1:8889'),
                      patch.object(client, 'chat', return_value=response),
                      contextlib.redirect_stdout(io.StringIO())):
                    self.assertEqual(pdfcheck.main(), expected)
