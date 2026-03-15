import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from main import select_dynamic_markets

def test_select_dynamic_markets_success():
    with patch("main.requests.get") as mock_get:
        mock_response = MagicMock()
        mock_response.json.return_value = [
            {"clobTokenIds": '["tok1", "tok2"]', "question": "q1", "category": "Crypto"},
            {"clobTokenIds": '["tok3"]', "question": "q2", "category": "basketball"}
        ]
        mock_get.return_value = mock_response
        
        tokens = select_dynamic_markets()
        assert tokens == [
            {"token_id": "tok1", "fee_type": "crypto", "is_yes": True, "match_token_id": "tok2", "question": "q1"},
            {"token_id": "tok2", "fee_type": "crypto", "is_yes": False, "match_token_id": "tok1", "question": "q1"},
            {"token_id": "tok3", "fee_type": "sports", "is_yes": True, "question": "q2"},
        ]

def test_select_dynamic_markets_dict_success():
    with patch("main.requests.get") as mock_get:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [
                {"clobTokenIds": '["tok1", "tok2"]', "question": "q1", "category": "Crypto"},
            ]
        }
        mock_get.return_value = mock_response
        
        tokens = select_dynamic_markets()
        assert tokens == [
            {"token_id": "tok1", "fee_type": "crypto", "is_yes": True, "match_token_id": "tok2", "question": "q1"},
            {"token_id": "tok2", "fee_type": "crypto", "is_yes": False, "match_token_id": "tok1", "question": "q1"},
        ]

def test_select_dynamic_markets_fallback():
    with patch("main.requests.get") as mock_get:
        # Simulate network failure
        mock_get.side_effect = Exception("API down")
        
        tokens = select_dynamic_markets()
        assert tokens == [{"token_id": "tok1", "fee_type": "crypto"}]

@pytest.mark.asyncio
@patch("joblib.load")
@patch("main.PolyWebsocketClient")
@patch("main.SentimentWorker")
@patch("main.SQLiteHarvester")
@patch("main.select_dynamic_markets", return_value=[{"token_id": "tok1", "fee_type": "crypto", "question": "q1"}])
async def test_main_model_loading(mock_select, mock_harvester, mock_sw, mock_ws, mock_joblib):
    import main
    import numpy as np
    main.running = False # Break the infinite loop
    mock_ws.return_value.connect = AsyncMock()
    mock_harvester.return_value.run_harvester_loop = AsyncMock()
    
    # Mock model returns valid predict_proba output
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([[0.5, 0.5]])
    mock_joblib.return_value = mock_model
    
    with patch("core.config.MODEL_PATH", "fake_path.pkl"):
        await main.main()
        
    mock_joblib.assert_called_once_with("fake_path.pkl")
    mock_sw.assert_called_once()
    mock_ws.assert_called_once()

@pytest.mark.asyncio
@patch("main.PolyWebsocketClient")
@patch("main.SentimentWorker")
@patch("main.SQLiteHarvester")
@patch("main.select_dynamic_markets", return_value=[{"token_id": "tok1", "fee_type": "crypto", "question": "q1"}])
async def test_main_fails_without_model_path(mock_select, mock_harvester, mock_sw, mock_ws):
    import main
    main.running = False
    mock_ws.return_value.connect = AsyncMock()
    mock_harvester.return_value.run_harvester_loop = AsyncMock()
    
    with patch("core.config.MODEL_PATH", ""):
        with pytest.raises(RuntimeError, match="MODEL_PATH is not configured"):
            await main.main()

@pytest.mark.asyncio
@patch("joblib.load")
@patch("main.PolyWebsocketClient")
@patch("main.SentimentWorker")
@patch("main.SQLiteHarvester")
@patch("main.select_dynamic_markets", return_value=[{"token_id": "tok1", "fee_type": "crypto", "question": "q1"}])
async def test_main_fails_on_invalid_model(mock_select, mock_harvester, mock_sw, mock_ws, mock_joblib):
    import main
    main.running = False
    mock_ws.return_value.connect = AsyncMock()
    mock_harvester.return_value.run_harvester_loop = AsyncMock()
    
    # Simulate model that returns invalid predict_proba output
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = None  # Invalid output
    mock_joblib.return_value = mock_model
    
    with patch("core.config.MODEL_PATH", "fake_path.pkl"):
        with pytest.raises(RuntimeError, match="Model validation failed"):
            await main.main()
