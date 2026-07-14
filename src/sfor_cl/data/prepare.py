import random


def deterministic_indices(length: int, count: int, seed: int = 42) -> tuple[int, ...]:
    if length < 0 or count < 0:
        raise ValueError("length and count must be non-negative")
    if count > length:
        raise ValueError(f"requested count {count} exceeds dataset length {length}")
    return tuple(sorted(random.Random(seed).sample(range(length), count)))


def deterministic_split(
    length: int, test_count: int, seed: int = 42
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    test = deterministic_indices(length, test_count, seed)
    test_set = set(test)
    train = tuple(index for index in range(length) if index not in test_set)
    return train, test


def select_train_test_indices(
    length: int, train_count: int, test_count: int, seed: int = 42
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if train_count + test_count > length:
        raise ValueError("requested train and test samples exceed dataset length")
    test = deterministic_indices(length, test_count, seed)
    test_set = set(test)
    train_pool = tuple(index for index in range(length) if index not in test_set)
    selected_positions = deterministic_indices(len(train_pool), train_count, seed)
    train = tuple(sorted(train_pool[position] for position in selected_positions))
    return train, test
