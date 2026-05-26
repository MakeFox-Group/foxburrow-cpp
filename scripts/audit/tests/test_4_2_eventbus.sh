#!/bin/bash
# 4.2 — EventBus typed pub/sub scaffold.
source "$(dirname "$0")/../lib_common.sh"

B="$REPO_ROOT/include/foxburrow/event_bus.hpp"
require_file "$B"
require_grep "publish" "$B"
require_grep "subscribe" "$B"
grep -qE 'type_index|typeid' "$B" || flunk "no typeid/type_index dispatch in event_bus.hpp"
pass "EventBus declared with publish/subscribe + typeid dispatch"
