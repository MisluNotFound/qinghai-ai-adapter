### Configuration

The adapter requires the following environment variables to be set:

- `TARGET_API_URL`: The base URL of the target API.
- `TARGET_API_KEY`: The API key for authenticating requests to the target API.
- `TARGET_API_ENDPOINT`: The endpoint path for the target API's chat completions endpoint. Defaults to `/chat/completions/`.
- `PORT`: The port on which the adapter service will run. Defaults to `8000`.