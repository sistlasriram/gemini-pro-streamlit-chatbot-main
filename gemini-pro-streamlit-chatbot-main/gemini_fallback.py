from google.genai import errors as genai_errors


def _ordered_models(current_model, fallback_models):
    return [current_model, *(model for model in fallback_models if model != current_model)]


def send_chat_message(client, chat, current_model, message, fallback_models):
    history = list(chat.get_history())
    last_error = None

    for model in _ordered_models(current_model, fallback_models):
        candidate_chat = (
            chat
            if model == current_model
            else client.chats.create(model=model, history=history)
        )
        try:
            response = candidate_chat.send_message(message)
        except genai_errors.APIError as error:
            if error.code != 503:
                raise
            last_error = error
            continue
        return response, candidate_chat, model

    raise last_error


def generate_with_fallback(client, contents, primary_model, fallback_models):
    last_error = None

    for model in _ordered_models(primary_model, fallback_models):
        try:
            response = client.models.generate_content(model=model, contents=contents)
        except genai_errors.APIError as error:
            if error.code != 503:
                raise
            last_error = error
            continue
        return response, model

    raise last_error
