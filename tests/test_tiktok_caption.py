"""Caption regression tests. Browser, upload, clock and all HTTP are simulated."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from selenium.webdriver.common.keys import Keys

from core import cancel_manager, v2_auto_uploader as uploader


TITLE = 'Could you fix this Porsche before the inspector finishes lunch?'
TAGS = '#flooddamagedporsche #salvageporsche #porsche911restoration #rebuilttitle #vehicleinspection'
CAPTION = f'{TITLE} - Part 1 {TAGS}'


class CaptionBox:
    tag_name = 'div'

    def __init__(self, text='', visible=True):
        self.text = text
        self.visible = visible
        self.writes = []
        self.reject_typing = False
        self.max_length = None
        self.on_blur = None

    def is_displayed(self):
        return self.visible

    def is_enabled(self):
        return True

    def get_attribute(self, name):
        return self.text if name in ('innerText', 'value') else None

    def click(self):
        pass

    def set_text(self, text):
        self.text = text[:self.max_length] if self.max_length is not None else text

    def send_keys(self, *keys):
        if keys == (Keys.CONTROL, 'a') or keys == (Keys.ESCAPE,):
            return
        if keys == (Keys.TAB,):
            if self.on_blur:
                self.on_blur(self)
            return
        if keys == (Keys.BACKSPACE,):
            self.text = ''
            return
        if self.reject_typing:
            raise RuntimeError('ChromeDriver only supports characters in the BMP')
        self.writes.append(keys[0])
        self.set_text(keys[0])


class CaptionTests(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        self.addCleanup(cancel_manager.reset_cancel)
        self.now = 0.0
        self.enterContext(patch.object(uploader.time, 'monotonic', side_effect=lambda: self.now))
        self.enterContext(patch.object(uploader.time, 'time', side_effect=lambda: self.now))
        self.enterContext(patch.object(uploader.time, 'sleep', side_effect=self.sleep))
        self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError('No HTTP')))
        self.logs = Mock()
        self.box = CaptionBox()
        self.boxes = [self.box]
        self.driver = Mock(current_url='https://www.tiktok.com/tiktokstudio/upload')
        self.driver.find_elements.side_effect = lambda *args: self.boxes
        self.driver.execute_script.side_effect = self.execute
        self.post_clicks = 0
        self.caption_at_post = []
        self.paste_works = True

    def sleep(self, seconds):
        self.now += seconds

    def execute(self, script, *args):
        if script == uploader._CAPTION_PASTE_SCRIPT:
            if self.paste_works:
                args[0].set_text(args[1])
            return self.paste_works
        if 'cover-info-tip' in script:
            return 'GOOD'
        if 'var mainBtn =' in script:
            self.post_clicks += 1
            self.caption_at_post.append(self.box.text)
            return 'POST_CLICKED'
        if 'return "CLICKED_CONFIRM"' in script:
            self.driver.current_url = 'https://www.tiktok.com/tiktokstudio/content'
            return 'SUCCESS'
        return None

    def ensure(self, caption=CAPTION, **kwargs):
        return uploader._ensure_tiktok_caption(self.driver, caption, 1, 2, log_cb=self.logs, **kwargs)

    def upload(self, caption=CAPTION, on_uploaded=None):
        def finish_upload(*args, **kwargs):
            if on_uploaded:
                on_uploaded()
            return True, 'OK'

        with (patch.object(uploader, '_probe_mp4_duration_sec', return_value=120),
              patch.object(uploader, '_wait_for_upload_file_input', return_value=(Mock(), '')),
              patch.object(uploader, '_wait_for_video_upload', side_effect=finish_upload)):
            return uploader._autott_upload_and_post_part(
                self.driver, 'video.mp4', caption, 1, 2, log_cb=self.logs)

    def test_porsche_filename_keeps_all_tags_and_post_gets_the_full_title(self):
        from core.v2_frame_sub_renderer import _sanitize_mp4_filename

        filename = _sanitize_mp4_filename(TITLE, TAGS, 1, 2)
        self.assertEqual([token for token in Path(filename).stem.split() if token.startswith('#')], TAGS.split())
        self.assertLessEqual(len(filename.removesuffix('.mp4').encode('utf-16-le')) // 2, 155)
        self.box.text = filename.removesuffix('.mp4')
        self.assertGreater(len(self.box.text), 18)
        self.assertEqual(self.upload(), (True, 'OK'))
        self.assertEqual(self.caption_at_post, [CAPTION])
        self.assertIn('5 hashtag', str(self.logs.call_args_list))

    def test_long_unrelated_caption_is_replaced(self):
        self.box.text = 'An old video title that is already more than eighteen characters #old'
        self.assertTrue(self.ensure()[0])
        self.assertEqual(self.box.text, CAPTION)

    def test_correct_caption_is_verified_without_retyping(self):
        self.box.text = CAPTION
        self.assertTrue(self.ensure()[0])
        self.assertEqual(self.box.writes, [])

    def test_next_part_replaces_the_previous_parts_caption(self):
        self.box.text = CAPTION
        part_two = CAPTION.replace('Part 1', 'Part 2')
        self.assertTrue(self.ensure(part_two)[0])
        self.assertEqual(self.box.text, part_two)

    def test_hidden_editor_is_ignored(self):
        decoy = CaptionBox('hidden caption', visible=False)
        self.boxes = [decoy, self.box]
        self.assertTrue(self.ensure()[0])
        self.assertEqual(decoy.text, 'hidden caption')
        self.assertEqual(self.box.text, CAPTION)

    def test_specific_caption_editor_has_priority_over_unrelated_textbox(self):
        other = CaptionBox('unrelated field')
        self.driver.find_elements.side_effect = lambda by, selector: (
            [self.box] if selector == uploader._CAPTION_EDITOR_SELECTORS[0] else [other, self.box])
        self.assertTrue(self.ensure()[0])
        self.assertEqual(other.text, 'unrelated field')

    def test_multiple_ambiguous_editors_stop_before_post(self):
        self.boxes = [CaptionBox('other editor'), self.box]
        ok, message = self.upload()
        self.assertFalse(ok)
        self.assertIn('Chưa bấm Đăng', message)
        self.assertEqual(self.post_clicks, 0)

    def test_missing_editor_stops_before_post(self):
        self.boxes = []
        self.assertFalse(self.upload()[0])
        self.assertEqual(self.post_clicks, 0)

    def test_caption_overwritten_at_upload_completion_is_repaired(self):
        self.box.text = CAPTION
        self.assertTrue(self.upload(on_uploaded=lambda: self.box.set_text(TITLE))[0])
        self.assertEqual(self.caption_at_post, [CAPTION])

    def test_waiting_post_button_rechecks_caption_on_the_next_attempt(self):
        original_execute = self.execute
        waiting = True

        def execute(script, *args):
            nonlocal waiting
            if 'var mainBtn =' in script and waiting:
                waiting = False
                self.box.set_text(TITLE)
                return 'WAITING'
            return original_execute(script, *args)

        self.driver.execute_script.side_effect = execute
        self.assertTrue(self.upload()[0])
        self.assertEqual(self.caption_at_post, [CAPTION])

    def test_keyboard_error_uses_paste_for_emoji_and_vietnamese(self):
        self.box.reject_typing = True
        expected = 'Chiếc xe ngập nước 🚗 hồi sinh thế nào? #phuchoi #ôtô'
        self.assertTrue(self.upload(expected)[0])
        self.assertEqual(self.caption_at_post, [expected])

    def test_all_input_methods_failing_stop_before_post(self):
        self.box.reject_typing = True
        self.paste_works = False
        ok, message = self.upload()
        self.assertFalse(ok)
        self.assertIn('Chưa bấm Đăng', message)
        self.assertEqual(self.post_clicks, 0)

    def test_truncation_that_loses_hashtags_stops_before_post(self):
        self.box.max_length = len(TITLE)
        self.assertFalse(self.upload()[0])
        self.assertEqual(self.post_clicks, 0)

    def test_editor_losing_tags_on_blur_stops_before_post(self):
        self.box.on_blur = lambda box: box.set_text(TITLE)
        self.assertFalse(self.upload()[0])
        self.assertEqual(self.post_clicks, 0)

    def test_rerender_during_readback_is_rechecked(self):
        reads = 0
        original_read = self.box.get_attribute

        def read(name):
            nonlocal reads
            reads += 1
            if reads == 2:
                self.box.text = TITLE
            return original_read(name)

        self.box.text = CAPTION
        self.box.get_attribute = read
        self.assertTrue(self.ensure()[0])
        self.assertEqual(self.box.text, CAPTION)

    def test_whitespace_and_unicode_composition_are_normalized(self):
        self.box.text = 'Ca\u0301c\u00a0cảnh đẹp\n#du lịch'
        self.assertTrue(self.ensure('Các cảnh đẹp #du lịch')[0])
        self.assertEqual(self.box.writes, [])

    def test_textarea_caption_reads_value(self):
        self.box.tag_name = 'textarea'
        self.assertTrue(self.ensure()[0])
        self.assertEqual(self.box.get_attribute('value'), CAPTION)

    def test_full_caption_is_never_silently_sliced_at_2100_characters(self):
        expected = 'x' * 2105 + ' #lasttag'
        self.assertTrue(self.ensure(expected)[0])
        self.assertEqual(self.box.text, expected)

    def test_empty_caption_stops_before_post(self):
        self.assertFalse(self.upload('')[0])
        self.assertEqual(self.post_clicks, 0)

    def test_abort_stops_without_editing(self):
        abort = threading.Event()
        abort.set()
        self.assertEqual(self.ensure(abort_ev=abort), (False, 'Đã dừng theo yêu cầu.'))
        self.assertEqual(self.box.writes, [])

    def test_cancel_is_not_swallowed_by_caption_retries(self):
        cancel_manager.request_cancel()
        with self.assertRaises(InterruptedError):
            self.ensure()
        self.assertEqual(self.box.writes, [])


class FilenameCaptionTests(unittest.TestCase):
    def filename(self, title, tags='', part=1, total=1):
        from core.v2_frame_sub_renderer import _sanitize_mp4_filename
        return _sanitize_mp4_filename(title, tags, part, total).removesuffix('.mp4')

    def test_short_filename_keeps_the_title_tags_and_part(self):
        self.assertEqual(self.filename('Short title', '#one #two', 2, 3),
                         'Short title - Part 2 #one #two')

    def test_source_part_numbers_remain_in_multipart_filenames(self):
        title = 'Part 2 #1 à Paris — #abc en hiver - Part 3'
        self.assertEqual(self.filename(title, '#voyage', 3, 3), f'{title} - Part 3 #voyage')

    def test_long_titles_keep_distinct_part_numbers_and_whole_hashtags(self):
        title = 'A long restoration title ' * 20 + ' - Part 99'
        names = [self.filename(title, TAGS, part, 3) for part in (1, 2, 3)]
        self.assertEqual(len(set(names)), 3)
        for part, name in enumerate(names, 1):
            self.assertIn(f' - Part {part} ', name)
            self.assertTrue(name.endswith(TAGS))
            self.assertLessEqual(len(name), 155)

    def test_tag_overflow_keeps_only_complete_tokens_in_their_original_order(self):
        tags = ['#' + 'x' * 160, '#cars', '#porsche'] + [f'#restoration{i:03d}' for i in range(20)]
        name = self.filename('Restoring a car', ' '.join(tags), 2, 2)
        kept = [token for token in name.split() if token.startswith('#')]
        self.assertTrue(kept)
        self.assertEqual(kept, [tag for tag in tags if tag in kept])
        self.assertIn('#cars', kept)
        self.assertIn(' - Part 2 ', name)
        self.assertLess(len(kept), len(tags))
        self.assertLessEqual(len(name), 155)

    def test_unicode_filename_respects_windows_units_and_keeps_emoji_intact(self):
        name = self.filename('🚗' * 150, '#ôtô #phụchồi', 2, 2)
        self.assertLessEqual(len(name.encode('utf-16-le')) // 2, 155)
        self.assertTrue(name.endswith(' - Part 2 #ôtô #phụchồi'))
        self.assertTrue(name.startswith('🚗'))

    def test_legacy_serialized_hashtags_and_empty_title(self):
        self.assertEqual(self.filename('', "['#one', '#two']", 2, 3), 'Part 2 #one #two')
        self.assertEqual(self.filename('', ''), 'Video_Final')


class SavedCaptionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manifest = self.root / 'manifest.json'

    def save(self, **fields):
        self.manifest.write_text(json.dumps(dict(job_id=7, **fields)), encoding='utf-8-sig')

    def test_manifest_caption_restores_all_tags_even_if_the_queue_only_has_a_title(self):
        self.save(caption=f'{TITLE} {TAGS}')
        self.assertEqual(uploader.load_saved_upload_caption(TITLE, self.manifest, 7), f'{TITLE} {TAGS}')

    def test_manifest_title_and_hashtag_list_restore_the_complete_caption(self):
        for tags in (TAGS, TAGS.split()):
            with self.subTest(tags=tags):
                self.save(title=TITLE, hashtags=tags)
                self.assertEqual(uploader.load_saved_upload_caption('', self.manifest, 7), f'{TITLE} {TAGS}')

    def test_caption_sidecar_restores_tags_when_manifest_has_only_a_title(self):
        self.save(title=TITLE)
        (self.root / 'caption.txt').write_text(f'{TITLE} {TAGS}\n', encoding='utf-8')
        self.assertEqual(uploader.load_saved_upload_caption(TITLE, self.manifest, 7), f'{TITLE} {TAGS}')

    def test_missing_or_invalid_manifest_uses_sidecar_then_the_supplied_caption(self):
        for content in (None, '{', '[]'):
            with self.subTest(content=content):
                if content is not None:
                    self.manifest.write_text(content, encoding='utf-8')
                self.assertEqual(uploader.load_saved_upload_caption(CAPTION, self.manifest, 7), CAPTION)
                sidecar = self.root / 'caption.txt'
                sidecar.write_text(f'{TITLE} {TAGS}', encoding='utf-8-sig')
                self.assertEqual(uploader.load_saved_upload_caption(TITLE, self.manifest, 7), f'{TITLE} {TAGS}')
                sidecar.unlink()

    def test_other_jobs_caption_is_ignored(self):
        self.save(caption='Other job #wrong')
        (self.root / 'caption.txt').write_text('Other job #wrong', encoding='utf-8')
        self.assertEqual(uploader.load_saved_upload_caption(CAPTION, self.manifest, 8), CAPTION)

    def test_action_story_keeps_the_caption_for_its_individual_part(self):
        self.save(work_mode='action_story', caption='First part #one')
        self.assertEqual(uploader.load_saved_upload_caption(CAPTION, self.manifest, 7), CAPTION)

    def test_batch_and_streaming_append_part_after_the_complete_source_title(self):
        title = 'Part 2: #1  #abc va où？ #source'
        self.save(title=title, hashtags=['#paris', '#été'], caption=f'{title} #paris #été')
        parts = [str(self.root / name) for name in ('one.mp4', 'two.mp4')]
        for path in parts:
            Path(path).touch()
        driver = Mock(current_url='offline')
        driver.execute_script.side_effect = [100, False]
        with (patch.object(uploader, '_attach_selenium', return_value=driver),
              patch.object(uploader, '_ensure_tiktok_upload_tab', return_value=(True, 'ok')),
              patch.object(uploader, '_navigate_next_part_to_upload'),
              patch.object(uploader.time, 'sleep'),
              patch.object(uploader, '_record_successful_post'),
              patch.object(uploader, '_autott_upload_and_post_part', return_value=(True, 'ok')) as post):
            self.assertTrue(uploader.upload_parts_via_tiktok_studio(
                '', '', parts, 'old title', manifest_path=self.manifest, job_id=7,
            )[0])
            stream = uploader.StreamingTikTokUploader(None, {}, 'old title', '', job_id=7)
            self.assertTrue(stream._upload_single_part(driver, parts[1], 2, 2, True)[0])
        self.assertEqual([call.args[2] for call in post.call_args_list], [
            f'{title} - Part {i} #paris #été' for i in (1, 2, 2)
        ])

    def test_labels_respect_original_title_even_without_ai_tags(self):
        for title in ('Part 2: #1 #abc, encore？', 'Part 2 #abc', 'Paris - Part 2'):
            with self.subTest(title=title):
                self.assertEqual(uploader._caption_for_part(title, title, 2, 2), f'{title} - Part 2')
                self.assertEqual(uploader._caption_for_part(title, title, 1, 1), title)

    def test_legacy_caption_only_splits_a_final_hashtag_block(self):
        title = 'Part 20 #abc à Paris #1'
        caption = f'{title} #été #voyage'
        expected = f'{title} - Part 2 #été #voyage'
        self.assertEqual(uploader._caption_for_part(caption, '', 2, 2), expected)
        self.assertEqual(uploader._caption_for_part(expected, '', 2, 2), expected)
        self.assertEqual(uploader._caption_for_part('', '', 2, 2), '')


if __name__ == '__main__':
    unittest.main()
