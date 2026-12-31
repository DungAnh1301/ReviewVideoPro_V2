"""Pure presentation tests for authenticated VPS upload predictions."""

from datetime import datetime, timezone
import unittest

from core.channel_schedule import channel_schedule_view


FIRST_ID = 'UC' + 'A' * 22
SECOND_ID = 'UC' + 'B' * 22


class ChannelScheduleTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 24, 16, 0, tzinfo=timezone.utc)
        self.channel = {'name': 'Daily channel', 'youtube_url': '@daily'}
        self.remote = [{
            'channel_id': FIRST_ID,
            'channel_url': 'https://www.youtube.com/@daily',
            'channel_name': 'Daily channel',
        }]
        self.schedule = {
            'slot_text': '08:00–08:30',
            'rate_short_text': 'TB 1 video/ngày',
            'daily_regular': True,
            'history_complete': True,
            'daily_active_days': 7,
            'daily_window_days': 7,
            'generated_at_utc': self.now.isoformat(),
            'timezone': 'Asia/Ho_Chi_Minh',
        }

    def view(self, *, channel=None, schedules=None, remote=None, **state):
        options = {'connected': True, 'fetched': True, 'now': self.now}
        options.update(state)
        return channel_schedule_view(
            self.channel if channel is None else channel,
            {FIRST_ID: self.schedule} if schedules is None else schedules,
            self.remote if remote is None else remote,
            **options,
        )

    def test_daily_marker_and_compact_rate_keep_full_tooltip(self):
        view = self.view()
        self.assertEqual(view.text, '08:00–08:30 · ~1/ngày')
        self.assertTrue(view.daily_regular)
        self.assertIn('TB 1 video/ngày', view.tooltip)
        self.assertIn('UTC+7', view.tooltip)
        self.assertIn('7 ngày', view.tooltip)

    def test_daily_posting_can_have_unstable_hours(self):
        self.schedule['slot_text'] = 'Giờ đăng chưa ổn định'
        view = self.view()
        self.assertTrue(view.daily_regular)
        self.assertIn('Giờ đăng chưa ổn định', view.text)

    def test_stable_hours_do_not_imply_daily_posting(self):
        self.schedule.update(daily_regular=False, daily_active_days=4)
        view = self.view()
        self.assertIn('08:00–08:30', view.text)
        self.assertFalse(view.daily_regular)

    def test_legacy_average_and_slots_do_not_create_daily_marker(self):
        self.schedule = {
            'slot_text': '08:00–08:30',
            'rate_badge_text': 'TB 1 video/ngày',
        }
        view = self.view()
        self.assertIn('~1/ngày', view.text)
        self.assertFalse(view.daily_regular)

    def test_dormant_channel_has_no_daily_marker(self):
        self.schedule['is_dormant'] = True
        self.assertFalse(self.view().daily_regular)

    def test_incomplete_history_has_no_daily_marker(self):
        self.schedule['history_complete'] = False
        self.assertFalse(self.view().daily_regular)

    def test_freshness_uses_vietnam_date_at_utc_day_boundary(self):
        self.schedule['generated_at_utc'] = '2026-12-24T18:00:00Z'
        now = datetime(2026, 12, 25, 1, 0, tzinfo=timezone.utc)
        self.assertTrue(self.view(now=now).daily_regular)

    def test_previous_vietnam_date_clears_marker_with_same_utc_date(self):
        self.schedule['generated_at_utc'] = '2026-12-24T16:50:00Z'
        now = datetime(2026, 12, 24, 17, 10, tzinfo=timezone.utc)
        view = self.view(now=now)
        self.assertFalse(view.daily_regular)
        self.assertIn('08:00–08:30', view.text)

    def test_invalid_or_naive_generation_time_cannot_confirm_daily_posting(self):
        for timestamp in ('invalid', '2026-12-24T16:00:00', None):
            with self.subTest(timestamp=timestamp):
                self.schedule['generated_at_utc'] = timestamp
                self.assertFalse(self.view().daily_regular)

    def test_canonical_channel_url_maps_to_matching_uc_id(self):
        self.channel['youtube_url'] = 'https://www.youtube.com/channel/' + FIRST_ID
        self.assertTrue(self.view().daily_regular)

    def test_matching_current_url_takes_priority_over_saved_id(self):
        self.channel['vps_channel_id'] = SECOND_ID
        schedules = {FIRST_ID: self.schedule, SECOND_ID: {'slot_text': 'Wrong source'}}
        self.assertIn('08:00–08:30', self.view(schedules=schedules).text)

    def test_same_name_does_not_match_a_different_channel_handle(self):
        self.channel['youtube_url'] = '@other-channel'
        view = self.view()
        self.assertEqual(view.text, 'Chưa xác minh kênh')
        self.assertFalse(view.daily_regular)

    def test_stale_saved_id_cannot_match_a_different_current_link(self):
        self.channel.update(youtube_url='@other-channel', vps_channel_id=FIRST_ID)
        view = self.view()
        self.assertEqual(view.text, 'Chưa xác minh kênh')
        self.assertFalse(view.daily_regular)

    def test_disconnected_view_hides_cached_prediction(self):
        view = self.view(connected=False)
        self.assertEqual(view.text, 'Đăng nhập VPS để xem')
        self.assertFalse(view.daily_regular)

    def test_linked_channel_loads_then_learns_when_no_prediction_exists(self):
        loading = self.view(schedules={}, fetched=False)
        learning = self.view(schedules={}, fetched=True)
        self.assertEqual(loading.text, 'Đang tải giờ đăng')
        self.assertEqual(learning.text, 'Đang học giờ đăng')
        self.assertFalse(loading.daily_regular)
        self.assertFalse(learning.daily_regular)

    def test_missing_slot_uses_learning_label(self):
        self.schedule.pop('slot_text')
        self.schedule['daily_regular'] = False
        self.assertIn('Đang học giờ đăng', self.view().text)

    def test_request_error_is_explained_without_a_cached_prediction(self):
        view = self.view(schedules={}, error='Mất kết nối VPS')
        self.assertEqual(view.text, 'Chưa tải được giờ đăng')
        self.assertEqual(view.tooltip, 'Mất kết nối VPS')
        self.assertFalse(view.daily_regular)

    def test_failed_refresh_keeps_cached_schedule_and_removes_daily_marker(self):
        view = self.view(error='Mất kết nối VPS')
        self.assertIn('08:00–08:30', view.text)
        self.assertIn('Dữ liệu lần tải trước', view.tooltip)
        self.assertIn('Mất kết nối VPS', view.tooltip)
        self.assertFalse(view.daily_regular)

    def test_weekly_rate_and_multiple_slots_have_compact_text(self):
        self.schedule.update(
            slot_text='08:00 · 20:00',
            rate_short_text='4 video/7 ngày',
            daily_regular=False,
        )
        self.assertEqual(self.view().text, '08:00, 20:00 · 4 video/tuần')

    def test_group_picks_actual_next_timestamp_across_midnight(self):
        channel = {'members': [
            {'name': 'After midnight', 'youtube_url': '@daily'},
            {'name': 'Before midnight', 'youtube_url': '@evening'},
        ]}
        remote = [*self.remote, {'channel_id': SECOND_ID, 'channel_url': '@evening'}]
        schedules = {
            FIRST_ID: dict(self.schedule, next_est_utc='2026-12-24T17:20:00Z'),
            SECOND_ID: dict(self.schedule, next_est_utc='2026-12-24T16:50:00Z', daily_regular=False),
        }
        view = self.view(channel=channel, schedules=schedules, remote=remote)
        self.assertEqual(view.text, 'Sớm nhất 23:50 · Before midnight')
        self.assertFalse(view.daily_regular)
        self.assertEqual(view.next_at, datetime(2026, 12, 24, 16, 50, tzinfo=timezone.utc))
        self.assertIn('After midnight', view.tooltip)
        self.assertIn('Before midnight', view.tooltip)

    def test_vps_time_is_visible_even_without_a_habitual_slot(self):
        self.schedule.update(slot_text='Giờ đăng chưa ổn định', next_est_utc='2026-12-24T17:20:00Z')
        view = self.view()
        self.assertIn('Dự kiến mai 00:20', view.text)
        self.assertIn('Giờ đăng chưa ổn định', view.tooltip)
        self.assertIn('00:20', view.tooltip)

    def test_group_skips_expired_estimates_and_keeps_the_current_minute(self):
        channel = {'members': [self.channel, {'name': 'Now', 'youtube_url': '@now'}]}
        remote = [*self.remote, {'channel_id': SECOND_ID, 'channel_url': '@now'}]
        schedules = {
            FIRST_ID: dict(self.schedule, next_est_utc='2026-12-24T15:59:59Z'),
            SECOND_ID: dict(self.schedule, next_est_utc='2026-12-24T16:00:00Z'),
        }
        view = self.view(channel=channel, schedules=schedules, remote=remote, now=self.now.replace(second=30))
        self.assertEqual(view.text, 'Sớm nhất 23:00 · Now')
        later = self.view(channel=channel, schedules=schedules, remote=remote, now=self.now.replace(minute=1))
        self.assertIsNone(later.next_at)
        self.assertNotIn('Đang trong khung', later.text)

    def test_group_daily_marker_follows_the_displayed_member(self):
        channel = {'members': [
            {'name': 'Later irregular channel', 'youtube_url': '@daily'},
            {'name': 'Daily next channel', 'youtube_url': '@evening'},
        ]}
        remote = [*self.remote, {'channel_id': SECOND_ID, 'channel_url': '@evening'}]
        schedules = {
            FIRST_ID: dict(self.schedule, next_est_utc='2026-12-24T17:20:00Z', daily_regular=False),
            SECOND_ID: dict(self.schedule, next_est_utc='2026-12-24T16:50:00Z'),
        }
        view = self.view(channel=channel, schedules=schedules, remote=remote)
        self.assertTrue(view.daily_regular)
        self.assertIn('Daily next channel', view.text)

    def test_group_next_day_label_is_based_on_vietnam_time(self):
        channel = {'members': [
            {'name': 'Daily next channel', 'youtube_url': '@daily'},
            {'name': 'Unknown channel', 'youtube_url': '@unknown'},
        ]}
        self.schedule['next_est_utc'] = '2026-12-24T17:20:00Z'
        view = self.view(channel=channel)
        self.assertEqual(view.text, 'Sớm nhất Mai 00:20 · Daily next channel')

    def test_legacy_group_shows_known_member_without_guessing_next_timestamp(self):
        channel = {'members': [
            self.channel,
            {'name': 'Unknown channel', 'youtube_url': '@unknown'},
        ]}
        view = self.view(channel=channel)
        self.assertIn('08:00–08:30', view.text)
        self.assertIn('Daily channel', view.text)
        self.assertIsNone(view.next_at)


if __name__ == '__main__':
    unittest.main()
