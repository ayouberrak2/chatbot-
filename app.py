"""Shipment tracking and customer support workspace."""

import math
import os
from html import escape
from time import monotonic

import pydeck as pdk
import requests
import streamlit as st
from dotenv import load_dotenv

from src.data.demo_shipments import SHIPMENTS
from src.model.benchmark_serving import stream_chat

load_dotenv()
URL = os.getenv("CHATBOT_API_URL", "http://127.0.0.1:8000/v1").rstrip("/")
MODEL = os.getenv("CHATBOT_MODEL", "support")
GREEN = [0, 105, 86]


def shipment_snapshot(tracking_id, index):
    shipment = SHIPMENTS[tracking_id]
    last = len(shipment["stops"]) - 1
    stops = [
        stop if number <= index else {
            **stop, "time": None, "status": "Livraison prévue" if number == last else "Étape prévue",
        }
        for number, stop in enumerate(shipment["stops"])
    ]
    return {**shipment, "stops": stops, "delivered": index == last}


def advance_scan(tracking_id):
    last = len(SHIPMENTS[tracking_id]["stops"]) - 1
    index = min(st.session_state.scan_indices[tracking_id] + 1, last)
    st.session_state.scan_indices[tracking_id] = index
    if index == last:
        st.session_state.playing = None


@st.fragment(run_every=4)
def play_route(tracking_id):
    if st.session_state.playing == tracking_id and monotonic() >= st.session_state.next_scan_at:
        st.session_state.next_scan_at = monotonic() + 4
        advance_scan(tracking_id)
        st.rerun()


def last_scan(shipment):
    return next(stop for stop in reversed(shipment["stops"]) if stop["time"])


def shipment_map(shipment):
    stops = shipment["stops"]
    current = last_scan(shipment)
    last_index = stops.index(current)
    path = [stop["point"] for stop in stops]
    points = [
        {**stop, "index": index, "map_status": stop["status"], "color": GREEN if stop == current
         else [87, 112, 106] if stop["time"] else [242, 167, 85]}
        for index, stop in enumerate(stops)
    ]
    layers = [
        pdk.Layer("PathLayer", [{"path": path}], get_path="path",
                  get_color=[140, 158, 150], width_min_pixels=3),
        pdk.Layer("PathLayer", [{"path": path[:last_index + 1]}], get_path="path",
                  get_color=GREEN, width_min_pixels=5),
        pdk.Layer("ScatterplotLayer", [current], get_position="point", radius_min_pixels=18,
                  get_fill_color=[0, 105, 86, 52]),
        pdk.Layer("ScatterplotLayer", points, id="shipment-stops", get_position="point", get_fill_color="color",
                  radius_min_pixels=8, pickable=True, auto_highlight=True, stroked=True, line_width_min_pixels=2,
                  get_line_color=[255, 255, 255]),
        pdk.Layer("TextLayer", [current], get_position="point", get_text="city",
                  get_color=[16, 50, 43], get_size=15, get_pixel_offset=[0, -24]),
    ]
    longitudes, latitudes = zip(*path)
    west, east = min(longitudes), max(longitudes)
    south, north = min(latitudes), max(latitudes)
    span = max(east - west, (north - south) / math.cos(math.radians((south + north) / 2)))
    view = pdk.ViewState(
        longitude=(west + east) / 2,
        latitude=(south + north) / 2,
        zoom=min(11, math.log2(290 / max(span, 0.02))),
    )
    return pdk.Deck(
        layers=layers, initial_view_state=view, map_style="light", map_provider="carto",
        tooltip={"text": "{city}\n{map_status}"},
    )


def timeline(shipment):
    current = last_scan(shipment)
    rows = []
    for stop in reversed(shipment["stops"]):
        style = "current" if stop == current else "completed" if stop["time"] else "pending"
        date = stop["time"] or (shipment["estimate"] if stop is shipment["stops"][-1] else "À venir")
        rows.append(
            f'<li class="{style}"><strong>{escape(stop["status"])}</strong>'
            f'<span>{escape(stop["city"])} · {escape(date)}</span></li>'
        )
    st.markdown(f'<ol class="shipment-timeline">{"".join(rows)}</ol>', unsafe_allow_html=True)


def reply(history, tracking_id, shipment):
    scan = last_scan(shipment)
    context = (
        "Tu es l’assistant du tableau de suivi. Réponds dans la langue du client. "
        "Les données suivantes sont fictives et servent à la démonstration. "
        "Pour cette commande, utilise uniquement les informations fournies. "
        "Indique clairement si une information manque. Tu peux expliquer le suivi, "
        "mais tu ne peux pas modifier un colis, effectuer un remboursement ni joindre un agent. "
        f"Commande {tracking_id}. Transporteur {shipment['carrier']}. "
        f"Dernier scan à {scan['city']} le {scan['time']}. Statut {scan['status']}. "
        f"Destination {shipment['stops'][-1]['city']}. "
        + ("La livraison est terminée." if shipment["delivered"] else f"Arrivée estimée {shipment['estimate']}.")
    )
    payload = {
        "model": MODEL, "messages": [{"role": "system", "content": context}, *history],
        "temperature": 0, "max_tokens": 256, "stream": True,
    }
    for event in stream_chat(URL + "/chat/completions", payload, os.getenv("CHATBOT_API_KEY")):
        for choice in event["choices"]:
            content = choice["delta"].get("content")
            if content:
                yield content


def render_chat(tracking_id, shipment):
    histories = st.session_state.setdefault("chats", {})
    history = histories.setdefault(tracking_id, [])
    scan = last_scan(shipment)
    with st.sidebar:
        st.subheader("Assistant livraison")
        st.caption(f"{tracking_id} · {scan['status']}")
        transcript = st.container(height=390, border=False)
        if not history:
            with transcript.chat_message("assistant"):
                st.markdown("Je peux vous aider à lire le suivi de cette commande.")
        for message in history:
            with transcript.chat_message(message["role"]):
                st.markdown(message["content"])

        summary = st.button(
            "Où est mon colis ?", icon=":material/location_on:", width="stretch", key="scan_summary",
        )
        question = st.chat_input("Votre message…", key=f"chat_{tracking_id}", max_chars=500)
        if summary or question:
            user_message = {"role": "user", "content": question or "Où est mon colis ?"}
            with transcript.chat_message("user"):
                st.markdown(user_message["content"])
            with transcript.chat_message("assistant"):
                if summary:
                    answer = (
                        f"Le dernier scan du colis **{tracking_id}** a eu lieu à **{scan['city']}** "
                        f"le {scan['time']}. "
                        + ("Le colis a été livré." if shipment["delivered"] else
                           f"La livraison vers **{shipment['stops'][-1]['city']}** "
                           f"est estimée au **{shipment['estimate']}**.")
                    )
                    st.markdown(answer)
                else:
                    try:
                        with st.spinner("Réponse en cours…"):
                            answer = st.write_stream(reply([*history[-4:], user_message], tracking_id, shipment))
                    except (requests.RequestException, RuntimeError, ValueError):
                        answer = ""
                        st.error("Le serveur de discussion est indisponible. Le suivi du colis reste accessible.")
                    else:
                        if not answer:
                            st.warning("L’assistant a renvoyé une réponse vide.")
            if answer:
                history.extend([user_message, {"role": "assistant", "content": answer}])
        if history and st.button("Effacer la conversation", width="stretch", key="clear_chat"):
            history.clear()
            st.rerun()


st.set_page_config(
    page_title="Suivi de livraison", page_icon=":material/local_shipping:",
    layout="wide", initial_sidebar_state="auto",
)
st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
        max-width: 86rem;
        padding: clamp(2.8rem, 5vw, 4.25rem) clamp(1rem, 3vw, 2.5rem) 2rem;
    }
    [data-testid="stSidebar"] { min-width: min(20rem, 100vw); }
    [data-testid="stSidebarContent"] { background: #fff; }
    [data-testid="stSidebarHeader"] { margin-bottom: 0; }
    [data-testid="stSidebarUserContent"] { padding-top: 0.7rem; }
    .tracking-hero {
        background: linear-gradient(110deg, #102a25 0%, #13473a 65%, #006956 100%);
        color: #f4fbf7;
        border-radius: 1.15rem;
        padding: clamp(1.15rem, 4vw, 2.3rem);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .tracking-hero h1 {
        color: inherit;
        padding: 0;
        margin: 0;
        font-size: clamp(1.75rem, 4vw, 2.65rem);
        letter-spacing: -.045em;
    }
    .tracking-hero p { color: #c9e2d8; margin: .45rem 0 0; }
    .tracking-hero .mode {
        color: #f4fbf7;
        background: #21584b;
        padding: .35rem .7rem;
        border-radius: .45rem;
        font-size: .85rem;
        white-space: nowrap;
    }
    .shipment-summary {
        display: grid;
        grid-template-columns: 1.05fr 1fr 1.35fr;
        overflow: hidden;
        border: 1px solid #dbe6e1;
        border-radius: .8rem;
        background: white;
    }
    .shipment-summary > div { padding: .95rem 1.1rem; min-width: 0; }
    .shipment-summary > div + div { border-left: 1px solid #e5ede8; }
    .shipment-summary small, .shipment-summary strong { display: block; }
    .shipment-summary small { color: #526962; margin-bottom: .4rem; }
    .shipment-summary strong { font-size: clamp(1rem, 1.75vw, 1.35rem); line-height: 1.25; }
    .shipment-summary .status-label { color: #006956; }
    .scan-progress { display: flex; gap: .3rem; margin-top: .8rem; }
    .scan-progress i { flex: 1; height: .3rem; border-radius: 1rem; background: #dce7e2; }
    .scan-progress i.done { background: #00836a; }
    .scan-selection {
        padding: .65rem .8rem;
        border-radius: .55rem;
        background: #edf6f2;
        color: #24473d;
    }
    .st-key-tracking-map, .st-key-tracking-events { background: #fff; }
    [data-testid="stDeckGlJsonChart"] { border-radius: .65rem; overflow: hidden; }
    .shipment-timeline { margin: .6rem 0 0; padding: 0; list-style: none; }
    .shipment-timeline li {
        position: relative;
        border-left: 2px solid #d8e4de;
        padding: 0 0 1.2rem 1.1rem;
        margin-left: .4rem;
    }
    .shipment-timeline li:last-child { border-color: transparent; padding-bottom: 0; }
    .shipment-timeline li::before {
        content: "";
        position: absolute;
        top: .27rem;
        left: -.38rem;
        width: .64rem;
        height: .64rem;
        border-radius: 50%;
        background: #729488;
        border: 2px solid white;
    }
    .shipment-timeline .current::before { background: #006956; box-shadow: 0 0 0 3px #bfe4d8; }
    .shipment-timeline .pending::before { background: #e7a04b; }
    .shipment-timeline span { display: block; color: #536b64; font-size: .85rem; }
    [data-testid="stChatMessage"] { border-radius: .8rem; overflow-wrap: anywhere; }
    [data-testid="stChatMessageContent"] { min-width: 0; }
    @media (max-width: 48rem) {
        [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap;
        }
        [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] > div {
            flex: 1 1 100%;
            min-width: 0;
        }
    }
    @media (max-width: 34rem) {
        .shipment-summary { grid-template-columns: 1fr 1fr; }
        .shipment-summary > div:last-child { grid-column: span 2; border: 0; border-top: 1px solid #e5ede8; }
    }
    </style>
    <div class="tracking-hero">
        <div><h1>Suivi de livraison</h1><p>Localisez votre colis et consultez son parcours.</p></div>
        <span class="mode">Données de démonstration</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if "shipment" not in st.session_state:
    st.session_state.shipment = next(iter(SHIPMENTS))
if "scan_indices" not in st.session_state:
    st.session_state.scan_indices = {ref: order["initial_scan"] for ref, order in SHIPMENTS.items()}
if "playing" not in st.session_state:
    st.session_state.playing = None

with st.form("tracking_lookup", border=False):
    field, action = st.columns([4, 1], vertical_alignment="bottom")
    tracking_input = field.text_input("Numéro de suivi", value=st.session_state.shipment, key="tracking_input")
    if action.form_submit_button("Rechercher", icon=":material/search:", width="stretch"):
        normalized = tracking_input.strip().upper()
        if normalized in SHIPMENTS:
            if normalized != st.session_state.shipment:
                st.session_state.playing = None
            st.session_state.shipment = normalized
        else:
            st.error("Numéro de suivi introuvable. La commande affichée reste sélectionnée.")
    st.caption(f"Numéros disponibles en démo · {' · '.join(SHIPMENTS)}")

tracking_id = st.session_state.shipment
scan_index = st.session_state.scan_indices[tracking_id]
shipment = shipment_snapshot(tracking_id, scan_index)
scan = last_scan(shipment)
origin, destination = shipment["stops"][0]["city"], shipment["stops"][-1]["city"]

if st.session_state.playing == tracking_id:
    play_route(tracking_id)

st.subheader(f"Commande {tracking_id}")
arrival_label = "Livré le" if shipment["delivered"] else "Livraison estimée"
arrival = scan["time"] if shipment["delivered"] else shipment["estimate"]
st.markdown(
    f"""
    <div class="shipment-summary">
      <div><small>Statut</small><strong class="status-label">{escape(scan['status'])}</strong></div>
      <div><small>Dernier scan</small><strong>{escape(scan['city'])}</strong></div>
      <div><small>{arrival_label}</small><strong>{escape(arrival)}</strong></div>
    </div>
    """,
    unsafe_allow_html=True,
)

map_column, events_column = st.columns([5, 3])
with map_column.container(border=True, key="tracking-map"):
    st.subheader(f"{origin} → {destination}")
    selected = st.pydeck_chart(
        shipment_map(shipment), height=390, key=f"map-{tracking_id}",
        on_select="rerun", selection_mode="single-object",
        alt=f"Trajet de {origin} à {destination}. Dernier scan à {scan['city']}.",
    )
    points = selected.selection.objects.get("shipment-stops", [])
    if points:
        stop = shipment["stops"][points[0]["index"]]
        st.markdown(
            f'<div class="scan-selection"><b>{escape(stop["city"])}</b> · {escape(stop["status"])}'
            f'{(" · " + escape(stop["time"])) if stop["time"] else ""}</div>',
            unsafe_allow_html=True,
        )
    st.caption("Trajet indicatif · Cliquez sur un point pour voir son étape")
with events_column.container(border=True, key="tracking-events"):
    st.subheader("Étapes du colis")
    scans = len(shipment["stops"])
    segments = "".join('<i class="done"></i>' if i <= scan_index else "<i></i>" for i in range(scans))
    st.markdown(f'<div class="scan-progress" aria-hidden="true">{segments}</div>', unsafe_allow_html=True)
    st.caption(f"{scan_index + 1} / {scans} étapes · {shipment['carrier']}")
    timeline(shipment)
    playing = st.session_state.playing == tracking_id
    playback, next_scan, reset = st.columns([1.2, 1, .65])
    if playback.button(
        "Pause" if playing else "Simuler", icon=":material/pause:" if playing else ":material/play_arrow:",
        key="play_route", width="stretch", disabled=shipment["delivered"],
        help="Rejoue les prochains scans fictifs à quatre secondes d’intervalle.",
    ):
        st.session_state.playing = None if playing else tracking_id
        st.session_state.next_scan_at = monotonic() + 4
        st.rerun()
    next_scan.button(
        "Scan suivant", key="next_scan", width="stretch",
        disabled=shipment["delivered"] or playing, on_click=advance_scan, args=(tracking_id,),
    )
    if reset.button("Rejouer", key="restart_route", width="stretch", help="Revenir au départ du trajet."):
        st.session_state.playing = None
        st.session_state.scan_indices[tracking_id] = 0
        st.rerun()

render_chat(tracking_id, shipment)
