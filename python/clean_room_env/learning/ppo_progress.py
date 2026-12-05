"""Environment-GT diagnostics only; these values never enter the policy or reward."""
from __future__ import annotations


class StageTracker:
    def __init__(self):
        self.ever_picked_up = False
        self.ever_correctly_stored = False
        self.closed_after_storage = False
        self.first_pickup_step = None
        self.first_storage_step = None
        self.first_completion_step = None
        self.empty_handed_drawer_attempts = 0
        self.empty_handed_drawer_accepted = 0
        self.empty_handed_before_storage_attempts = 0
        self.empty_handed_before_storage_accepted = 0

    def observe(self, action, outcome, progress, gt, step):
        accepted = outcome['status'] == 'accepted'
        if action['type'] in ('open_drawer', 'close_drawer') and not gt['held_before']:
            self.empty_handed_drawer_attempts += 1
            self.empty_handed_drawer_accepted += int(accepted)
            # The normal final close occurs empty-handed, so report it separately.
            if not self.ever_correctly_stored:
                self.empty_handed_before_storage_attempts += 1
                self.empty_handed_before_storage_accepted += int(accepted)
        if accepted and action['type'] == 'pickup' and gt['held_after']:
            self.ever_picked_up = True
            if self.first_pickup_step is None:
                self.first_pickup_step = step
        if progress['correct'] > 0:
            self.ever_correctly_stored = True
            if self.first_storage_step is None:
                self.first_storage_step = step
        if (accepted and action['type'] == 'close_drawer' and self.ever_correctly_stored
                and progress['complete'] and gt['drawers_closed']):
            self.closed_after_storage = True
            if self.first_completion_step is None:
                self.first_completion_step = step

    def summary(self):
        return dict(vars(self))


def stage_metrics(episodes):
    """Summaries require measured stage flags; old traces are not inferred."""
    if not episodes or not all('ever_picked_up' in e for e in episodes):
        return {}
    n = len(episodes)
    picked = sum(e['ever_picked_up'] for e in episodes)
    stored = sum(e['ever_correctly_stored'] for e in episodes)
    closed = sum(e['closed_after_storage'] for e in episodes)
    failures = dict(never_picked_up=0, picked_up_no_correct_storage=0,
                    storage_regressed=0, stored_not_closed=0)
    for e in episodes:
        if e['success']:
            continue
        if not e['ever_picked_up']:
            failures['never_picked_up'] += 1
        elif not e['ever_correctly_stored']:
            failures['picked_up_no_correct_storage'] += 1
        elif e['correct'] < e['total']:
            failures['storage_regressed'] += 1
        else:
            failures['stored_not_closed'] += 1
    return dict(pickup_rate=picked/n, ever_correctly_stored_rate=stored/n,
                closed_after_storage_rate=closed/n,
                stored_given_pickup=stored/picked if picked else None,
                closed_given_storage=closed/stored if stored else None,
                empty_handed_drawer_attempts=sum(e['empty_handed_drawer_attempts'] for e in episodes),
                empty_handed_drawer_accepted=sum(e['empty_handed_drawer_accepted'] for e in episodes),
                empty_handed_before_storage_attempts=sum(e['empty_handed_before_storage_attempts'] for e in episodes),
                empty_handed_before_storage_accepted=sum(e['empty_handed_before_storage_accepted'] for e in episodes),
                failure_stages=failures)
