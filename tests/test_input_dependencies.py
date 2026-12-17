from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.input_dependencies import (DependencyGraph, content_key, file_fingerprint,
                                     generation_dependencies, frame_fingerprint, video_fingerprint)
from core.model_adapter import Frame, Video


class InputDependencyTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(prompt='a scene', negative_prompt='bad', width=32, height=16,
                         frames=17, fps=16, seed=1, steps=2, guidance=5, options={})
        self.inputs = dict(source={'sha256': 'source'}, mask={'sha256': 'mask'},
                           references=[{'sha256': 'reference'}], controls={'depth': {'sha256': 'depth'}})

    def graph(self, spec=None, inputs=None, **kwargs):
        return generation_dependencies(spec or self.spec, inputs or self.inputs,
                                       model_identity='test-model', **kwargs)

    def test_depth_only_edit_keeps_prompt_source_reference_preprocessing(self):
        first = self.graph()
        changed = deepcopy(self.inputs)
        changed['controls']['depth'] = {'sha256': 'new-depth'}
        second = self.graph(inputs=changed)
        self.assertEqual(set(second.changed(first)), {'control:depth', 'prepared:control:depth',
                          'conditioning', 'denoise', 'decode', 'final_frames'})
        for node in ('prompt_embeddings', 'negative_embeddings', 'source_features', 'reference_features'):
            self.assertEqual(first.keys[node], second.keys[node])

    def test_mask_semantics_precision_geometry_and_model_invalidate_relevant_nodes(self):
        first = self.graph()
        spec = dict(self.spec, black_generates=True)
        self.assertEqual(set(self.graph(spec=spec).changed(first)),
            {'mask', 'prepared:mask', 'conditioning', 'denoise', 'decode', 'final_frames'})
        resized = self.graph(spec=dict(self.spec, width=64))
        self.assertIn('source_features', resized.changed(first))
        self.assertNotIn('prompt_embeddings', resized.changed(first))
        dtype = self.graph(tensor_context={'dtype': 'float16'})
        self.assertIn('prompt_embeddings', dtype.changed(first))
        model = generation_dependencies(self.spec, self.inputs, model_identity='new-model')
        self.assertIn('reference_features', model.changed(first))

    def test_sampling_edit_reuses_all_conditioning(self):
        first = self.graph()
        changed = self.graph(spec=dict(self.spec, steps=30))
        self.assertEqual(set(changed.changed(first)), {'sampling', 'denoise', 'decode', 'final_frames'})
        self.assertEqual(first.invalidated({'control:depth'}),
            ('control:depth', 'prepared:control:depth', 'conditioning', 'denoise', 'decode', 'final_frames'))

    def test_canonical_keys_and_invalid_graph_are_strict(self):
        self.assertEqual(content_key({'b': 1, 'a': 2}), content_key({'a': 2, 'b': 1}))
        for value in ({'a': float('nan')}, {'a': float('inf')}, {'a': object()}):
            with self.assertRaises(ValueError):
                content_key(value)
        graph = DependencyGraph().add('a', 1)
        with self.assertRaises(ValueError): graph.add('a', 2)
        with self.assertRaises(ValueError): graph.add('b', depends_on=('unknown',))
        with self.assertRaises(ValueError): graph.snapshot().invalidated({'unknown'})

    def test_media_hashes_use_content_geometry_and_fps_not_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / 'a', Path(folder) / 'b'
            a.write_bytes(b'same contents'); b.write_bytes(b'same contents')
            self.assertEqual(file_fingerprint(a), file_fingerprint(b))
            b.write_bytes(b'other content')
            self.assertNotEqual(file_fingerprint(a), file_fingerprint(b))
            with self.assertRaises(InterruptedError):
                file_fingerprint(a, should_stop=lambda: True)
        frame = Frame(2, 1, b'123456')
        resized = Frame(1, 2, b'123456')
        self.assertNotEqual(frame_fingerprint(frame), frame_fingerprint(resized))
        self.assertNotEqual(video_fingerprint(Video((frame,), 16)), video_fingerprint(Video((frame,), 24)))


if __name__ == '__main__':
    unittest.main()
