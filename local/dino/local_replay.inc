// Included inside DinoBoard's GameSessionWrapper. Replay the table's actual
// shuffles and canonical actions, including forced moves. Only the masked
// current seat and the public atom history enter get_ai_action().
py::dict local_replay(const py::dict& request, const std::vector<ActionId>& selected) {
  namespace swd = board_ai::sevenwondersduel;
  namespace game = swd::core;
  if (game_id_ != "sevenwondersduel" || external_obs_mode_) {
    throw std::invalid_argument("expected a dual-expansion truth session");
  }
  if (request["game_action_registry_version"].cast<int>() != game::kGameActionRegistryVersion ||
      request["game_action_registry_sha256"].cast<std::string>() != game::kGameActionRegistrySha256 ||
      request["chance_scope_registry_version"].cast<int>() != game::kChanceScopeRegistryVersion ||
      request["chance_scope_registry_sha256"].cast<std::string>() != game::kChanceScopeRegistrySha256) {
    throw py::type_error("action or chance registry mismatch");
  }

  auto& st = dynamic_cast<swd::SevenWondersDuelState&>(*bundle_->state);
  auto& core = st.core;
  core.ResetToInitial();
  st.prefix.clear();
  const int seat = request["ai_seat"].cast<int>();
  const auto tape = request["chance_tape"].cast<py::list>();
  std::size_t cursor = 0;
  const auto consume = [&] {
    while (core.IsChanceNode()) {
      const auto desc = core.CurrentChanceDescriptor();
      if (!desc || cursor >= tape.size()) throw std::invalid_argument("missing shuffle");
      const auto event = tape[cursor++].cast<py::dict>();
      const auto scope = event["scope"].cast<py::dict>();
      const auto index = static_cast<std::size_t>(desc->scope);
      const auto& expected = game::ChanceScopeRegistry().at(index);
      if (event["operation"].cast<std::string>() != "shuffle" ||
          event["semantic_scope_id"].cast<std::size_t>() != index ||
          event["invocation_index"].cast<unsigned>() != desc->invocation_index ||
          scope["deck"].cast<std::string>() != expected.deck ||
          scope["location"].cast<std::string>() != expected.location ||
          scope["reason"].cast<std::string>() != expected.reason) {
        throw std::invalid_argument("shuffle scope mismatch");
      }
      // The scope fixes the material kind. PHP records IDs within that deck.
      std::vector<int> remaining;
      for (const auto m : desc->sorted_material_ids) remaining.push_back(game::ToMaterialRef(m).value().id);
      auto candidates = event["candidates"].cast<std::vector<int>>();
      std::sort(candidates.begin(), candidates.end());
      const auto outcome = event["outcome"].cast<std::vector<int>>();
      if (candidates != remaining || outcome.size() != remaining.size()) {
        throw std::invalid_argument("shuffle candidates mismatch");
      }
      for (const auto id : outcome) {
        const auto it = std::find(remaining.begin(), remaining.end(), id);
        if (it == remaining.end()) throw std::invalid_argument("invalid shuffle permutation");
        if (remaining.size() > 1) core.ApplyAction(it - remaining.begin());
        remaining.erase(it);
      }
    }
  };

  // Match advance_forced: forced atoms never produce a tracker event.
  std::vector<std::pair<int, ActionId>> events;
  const auto observe = [&](ActionId atom) {
    const bool hidden = swd::is_private_atom(core.Data(), st.prefix, atom);
    events.emplace_back(core.CurrentPlayer(), hidden ? swd::atom::kHidden : atom);
    st.prefix.push_back(atom);
  };
  std::size_t count = 0;
  consume();
  for (const auto item : request["history"].cast<py::list>()) {
    if (core.IsTerminal()) throw std::invalid_argument("history exceeds game");
    const auto name = item.cast<std::string>();
    const auto actor = core.CurrentPlayer();
    if (actor == seat) ++count;
    const auto d = swd::current_decision(core);
    const auto it = std::find_if(d.options.begin(), d.options.end(), [&](auto id) {
      return core.ActionToString(actor, id) == name;
    });
    if (it == d.options.end()) throw std::invalid_argument("illegal replay action");
    const auto& atoms = d.atoms[it - d.options.begin()];
    while (board_ai::factored_extend_forced(d.atoms, st.prefix) < 0) {
      observe(atoms.at(st.prefix.size()));
    }
    core.ApplyAction(*it);
    st.prefix.clear();
    consume();
  }
  if (cursor != tape.size() || count != request["decision_index"].cast<std::size_t>()) {
    throw std::invalid_argument("unused shuffle or wrong decision index");
  }
  py::dict result;
  result["terminal"] = core.IsTerminal();
  result["actor"] = core.IsTerminal() ? py::none() : py::cast(core.CurrentPlayer());
  result["ai_decision_count"] = count;
  result["history_size"] = py::len(request["history"]);
  result["chance_cursor"] = cursor;
  if (core.IsTerminal() || core.CurrentPlayer() != seat ||
      (request.contains("validate_only") && request["validate_only"].cast<bool>())) return result;

  std::vector<std::string> legal, names;
  std::vector<game::Action> ids;
  for (const auto id : core.LegalActions()) legal.push_back(core.ActionToString(seat, id));
  result["legal_actions"] = legal;
  std::size_t used = 0;
  // Decree payments belong to the same table action. Never auto-play
  // anything beyond that boundary or generate chance events in its place.
  for (;;) {
    const auto d = swd::current_decision(core);
    int done;
    while ((done = board_ai::factored_extend_forced(d.atoms, st.prefix)) < 0) {
      const auto next = board_ai::factored_next_atoms(d.atoms, st.prefix);
      if (used == selected.size()) {
        swd::local_future_draft(core.MutableData(), nullptr);
        st.absorb_core();
        auto& view = ai_views_.at(seat);
        view = make_masked_state(st, st.schema_ref(), seat);
        auto& tracker = *ai_trackers_.at(seat);
        tracker_init(tracker, *bundle_, *view, seat);
        for (const auto& [actor, atom] : events) {
          view->begin_step_for_session_observe();
          tracker.observe_public_event(actor, atom, {});
        }
        ply_count_ = events.size();
        result["next_atoms"] = next;
        return result;
      }
      const auto choice = selected.at(used++);
      if (!std::binary_search(next.begin(), next.end(), choice)) {
        throw std::invalid_argument("illegal search atom");
      }
      observe(choice);
    }
    const auto id = d.options.at(done);
    ids.push_back(id);
    names.push_back(core.ActionToString(seat, id));
    core.ApplyAction(id);
    if (ids.size() == 2 || core.IsTerminal() || core.CurrentPlayer() != seat ||
        core.CurrentNodeKind() != game::NodeKind::kChoosePaymentPlan) break;
    st.prefix.clear();
  }
  if (used != selected.size()) throw std::invalid_argument("unused search atom");
  result["action_ids"] = ids;
  result["canonical_actions"] = names;
  return result;
}
