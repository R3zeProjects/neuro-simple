# Происхождение тестовых данных

- `test_data/struct_train.npz`, `struct_test_{11,22}.npz`, `struct_train_indices_{11,22}.npz`, `text_train_indices_{11,22}.npz`, `text_test_indices_{11,22}.npz`: сгенерированы скриптом `extra_checks.py` с фиксированными seed (`442001`, `551000+seed`, `92001+seed`, `40911+seed`, `seed+2000`).
- `external_fixture_reference/scikit_learn/digits.csv.gz`: импортирован из scikit-learn 1.8.0.
- Корпус Lee (`lee.cor`, `lee_background.cor`): не хранится в репозитории; восстанавливается через `external_fixture_reference/restore_lee.py` из локального `gensim` с проверкой SHA-256.
