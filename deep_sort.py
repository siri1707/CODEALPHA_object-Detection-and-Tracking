# utils/deep_sort.py
from deep_sort_realtime.deepsort_tracker import DeepSort

def create_tracker(max_age=30):
    """
    Create and return a Deep SORT tracker instance.
    """
    tracker = DeepSort(max_age=max_age)
    return tracker
