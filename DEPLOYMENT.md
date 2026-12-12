# Deploy the Will It Chart? project site

1. Push this project's contents to the existing [Will-It-Chart repository](https://github.com/Aayushx9/Will-It-Chart), retaining any useful original assets and history.
2. In GitHub, open **Settings → Pages**.
3. Select **Deploy from a branch**, choose the default branch and `/docs`, then save.
4. Use the Pages settings screen to copy the live URL after the first successful build; no site has been published by this workspace.
5. Verify charts and notebook links on the published subpath.

The static site displays the actual Python training artifacts and does not execute XGBoost in the browser. Use the notebook or `python -m src.demo` for training.
