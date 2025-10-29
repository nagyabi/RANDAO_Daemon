import argparse
import logging
import queue
from sys import argv
import threading
import traceback
from typing import Any
from fastapi import FastAPI
import requests
import uvicorn
import yaml

from backend import BackEnd
from tree.utils import Slot

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

parser = argparse.ArgumentParser(
    description="Run RANDAO Daemon server with a config file."
)

parser.add_argument(
    "config",
    type=str,
    help="Path to the configuration file",
)
args = parser.parse_args()

config_path: str = args.config
with open(config_path, "r") as f:
    config: dict = yaml.safe_load(f)


app = FastAPI()

front_queue: queue.Queue[tuple[str, dict, queue.Queue]] = queue.Queue()
back_queue: queue.Queue[str] = queue.Queue()

back_back_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

backend = BackEnd(config["run_path"], config)


def view_loop():
    logging.debug("VIEW LOOP STARTED")
    actions: dict[Slot, list[dict]] = {}
    slot: Slot | None = None
    slot_to_subcribe_urls: dict[Slot, str] = {}
    while True:
        try:
            # logging.debug("TRYING TO GET ANYTHING")
            method, data, response_queue = front_queue.get(block=False)
            logging.debug("I GOT ANYTHING")
            if method in ["start", "stop", "advance"]:
                logging.debug("Got that")
                back_queue.put(method)
                response_queue.put({"status": "ok"})
            elif method == "slot":
                if slot is None:
                    response_queue.put({
                        "status": "error",
                        "message": "Server not activated, no slot data",
                    })
                else:
                    response_queue.put({
                        "status": "ok",
                        "slot": slot.num,
                        "phase": "propose" if slot.phase == 0 else "vote",
                    })
            elif method == "actions":
                assert data["phase"] in ["propose", "vote"]
                assert type(data["slot"]) is int
                sl = Slot(data["slot"], phase=int(data["phase"] == "vote"))
                
                if sl in actions:
                    response_queue.put({
                        "status": "ok",
                        "slot": data["slot"],
                        "phase": data["phase"],
                        "actions": actions[sl],
                    })
                else:
                    response_queue.put({ 
                        "status": "pending",
                        "message": "Data does not exists for this slot"
                    })
                    if "subscribe_url" in data and data["subscribe_url"] not in slot_to_subcribe_urls:
                        subsc_url = data["subscribe_url"]
                        assert type(subsc_url) is str
                        slot_to_subcribe_urls[sl] = subsc_url
            front_queue.task_done()   
            
        except queue.Empty:
            pass
        
        try:
            desc, data = back_back_queue.get(block=False)
            if desc == "slot":
                slot = data
            elif desc == "actions":
                s, a = data
                assert type(s) is Slot
                assert type(a) is list
                
                actions[s] = a
                if s in slot_to_subcribe_urls:
                    try:
                        url = f'{slot_to_subcribe_urls[s]}'
                        payload = {
                            "slot": s.num,
                            "phase": s.phase,
                            "actions": a,
                        }
                        response = requests.post(url, json=payload, timeout=0.1)
                        response.raise_for_status()
                    except Exception:
                        logging.error("ERROR\n\n:"+traceback.format_exc())
            back_back_queue.task_done()
        except queue.Empty:
            pass

def back_loop():
    while True:
        try:
            method = back_queue.get()
            if method == "start":
                backend.start()
                back_back_queue.put("slot", backend.slot)
            elif method == "stop":
                backend.stop()
            elif method == "advance":
                actions = backend.progress()
                back_back_queue.put("slot", backend.slot)
                back_back_queue.put(("actions", (backend.slot, actions)))
        
        except Exception as e:
            # response_queue.put({"status": "error", "message": str(e)})
            logging.error("ERROR\n\n:"+traceback.format_exc())
        finally:
            back_queue.task_done()

api = config["api"]
view_key: str = api["view"]
write_key: str = api["write"]

@app.get("/start")
def start():
    logging.debug("YUHUU2")
    response = queue.Queue()
    front_queue.put(("start", None, response))
    logging.debug("YUHUU")
    answer = response.get()
    response.task_done()
    return answer

@app.get("/stop")
def stop():
    response = queue.Queue()
    front_queue.put(("stop", None, response))
    answer = response.get()
    response.task_done()
    return answer

@app.get("/advance")
def advance():
    response = queue.Queue()
    front_queue.put(("advance", None, response))
    answer = response.get()
    response.task_done()
    return answer

@app.post("/actions")
def actions(payload: dict):
    response = queue.Queue()
    front_queue.put(("actions", payload, response))
    answer = response.get()
    response.task_done()
    return answer

if __name__ == "__main__":
    threading.Thread(target=view_loop, daemon=True).start()
    threading.Thread(target=back_loop, daemon=True).start()


    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
    )