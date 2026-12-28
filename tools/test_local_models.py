import os
from pathlib import Path
import tempfile
import unittest

import client
from local_models import Embedder, join_boxes


class ReaderTest(unittest.TestCase):
    def test_detection_order_does_not_split_table_cells_across_rows(self):
        def cell(x, y, text):
            return ([[x, y], [x+25,y], [x+25,y+12], [x,y+12]], text, .9)
        cells = [cell(60,104,'2'), cell(1,60,'ITEM'), cell(2,102,'AB-4'), cell(55,61,'COUNT')]
        self.assertEqual(join_boxes(cells), 'ITEM COUNT\nAB-4 2')

    def test_unverified_local_graph_rejected_before_optional_runtime_import(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder);(d/'onnx').mkdir()
            (d/'onnx/model_qint8_arm64.onnx').write_bytes(b'no model')
            (d/'tokenizer.json').write_text('{}')
            with self.assertRaisesRegex(client.ApiError, 'digest'):
                Embedder(d)

    @unittest.skipUnless(os.environ.get('TEST_EMBEDDINGS'), 'requires the optional pinned model')
    def test_cross_language_semantics_and_vector_norm(self):
        engine = Embedder(Path(os.environ['TEST_EMBEDDINGS']))
        a,b,c=engine(['A cat is sleeping on the sofa.', 'Кот спит на диване.', 'Molecular diagnostics in hospitals.'])
        dot=lambda x,y:sum(i*j for i,j in zip(x,y,strict=True))
        self.assertAlmostEqual(dot(a,a),1,places=4)
        self.assertGreater(dot(a,b),dot(a,c))
