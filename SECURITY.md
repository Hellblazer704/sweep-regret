# Security

Report a problem privately through "Report a vulnerability" on the repository's Security tab.

The tool reads local files or an Optuna storage you name, and sends nothing anywhere. SQLite files
from MLflow are opened read-only. The HTML report loads nothing from the network, but it does contain
run names and scores, so check it before sharing.
