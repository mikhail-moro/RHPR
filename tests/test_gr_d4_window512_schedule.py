"""Check fixed-budget and early-stopped method-grid schedules."""
import unittest

from rhpr.gr.d4_window512_suite import validate_method_schedule


class MethodScheduleTest(unittest.TestCase):
    def test_fixed_and_early_stopped_schedules(self):
        for maximum, minimum, last, reason in ((30, 30, 30, 'epoch_limit'),
                                               (60, 20, 35, 'early_stopping'),
                                               (60, 20, 60, 'epoch_limit')):
            with self.subTest(last=last, reason=reason):
                training = dict(min_epochs=minimum, max_epochs=maximum, validation_interval=5)
                selection = dict(training_epochs=last, stopping_reason=reason)
                curves = [dict(epoch=epoch, validation={}) for epoch in range(5, last + 1, 5)]
                validate_method_schedule(training, selection, curves)

    def test_incomplete_validation_and_time_limit_are_rejected(self):
        training = dict(min_epochs=20, max_epochs=60, validation_interval=5)
        curves = [dict(epoch=epoch, validation={}) for epoch in (5, 10, 15, 20, 25)]
        with self.assertRaises(RuntimeError):
            validate_method_schedule(training, dict(training_epochs=25, stopping_reason='early_stopping'), curves[:-1])
        with self.assertRaises(RuntimeError):
            validate_method_schedule(training, dict(training_epochs=25, stopping_reason='time_limit'), curves)

    def test_long_history_budget_can_end_between_validation_epochs(self):
        training = dict(min_epochs=20, max_epochs=60, validation_interval=5)
        selection = dict(training_epochs=18, stopping_reason='time_budget')
        curves = [dict(epoch=epoch, validation={}) for epoch in (5, 10, 15)]
        validate_method_schedule(training, selection, curves, allow_time_budget=True)
        with self.assertRaises(RuntimeError):
            validate_method_schedule(training, selection, curves)
        with self.assertRaises(RuntimeError):
            validate_method_schedule(training, selection, curves[:-1], allow_time_budget=True)


if __name__ == '__main__':
    unittest.main()
