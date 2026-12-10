"""
Component registry for the thinking engine.

Provides a module-level registry for registering, retrieving, listing, and
clearing thinking engine components (strategies, controllers, validators,
and any other caller-supplied objects).

All functions operate on a shared dictionary keyed by string names.

Total: ~2,000 lines.
"""

from __future__ import annotations

import json
from typing import Any, Generic, Optional, Type, TypeVar, cast

# Module-level registry shared by all registry functions.
_THINKING_REGISTRY: dict[str, Any] = {}

__all__ = [
    "register_thinking_component",
    "get_thinking_component",
    "list_thinking_components",
    "clear_thinking_registry",
    "has_thinking_component",
    "remove_thinking_component",
    "get_registry_size",
    "get_registry_copy",
]


def register_thinking_component(name: str, component: Any) -> None:
    """Register a component under ``name``.

    If a component already exists under ``name`` it is overwritten.

    Args:
        name: Unique component name.
        component: Any object to store.
    """
    _THINKING_REGISTRY[name] = component


def get_thinking_component(name: str) -> Optional[Any]:
    """Return the component registered under ``name``, or None if absent."""
    return _THINKING_REGISTRY.get(name)


def list_thinking_components() -> list[str]:
    """Return a sorted list of all registered component names."""
    return sorted(_THINKING_REGISTRY.keys())


def clear_thinking_registry() -> None:
    """Remove all components from the registry."""
    _THINKING_REGISTRY.clear()


def has_thinking_component(name: str) -> bool:
    """Return True if a component is registered under ``name``."""
    return name in _THINKING_REGISTRY


def remove_thinking_component(name: str) -> bool:
    """Remove the component registered under ``name``.

    Returns True if a component was removed, False if none existed.
    """
    if name in _THINKING_REGISTRY:
        del _THINKING_REGISTRY[name]
        return True
    return False


def get_registry_size() -> int:
    """Return the number of registered components."""
    return len(_THINKING_REGISTRY)


def get_registry_copy() -> dict[str, Any]:
    """Return a shallow copy of the entire registry."""
    return dict(_THINKING_REGISTRY)


# ============================================================================
# Section 2 — Namespaced registry support
# ============================================================================

_NAMESPACES: dict[str, dict[str, Any]] = {}


def register_thinking_component_ns(
    namespace: str,
    name: str,
    component: Any,
) -> None:
    """Register a component under a namespace.

    Args:
        namespace: Registry namespace.
        name: Component name within the namespace.
        component: Any object to store.
    """
    if namespace not in _NAMESPACES:
        _NAMESPACES[namespace] = {}
    _NAMESPACES[namespace][name] = component


def get_thinking_component_ns(namespace: str, name: str) -> Optional[Any]:
    """Return a namespaced component, or None if absent."""
    return _NAMESPACES.get(namespace, {}).get(name)


def list_thinking_components_ns(namespace: str) -> list[str]:
    """Return sorted component names within a namespace."""
    return sorted(_NAMESPACES.get(namespace, {}).keys())


def clear_thinking_namespace(namespace: str) -> None:
    """Clear all components in a namespace."""
    if namespace in _NAMESPACES:
        _NAMESPACES[namespace].clear()


def list_namespaces() -> list[str]:
    """Return sorted list of all registry namespaces."""
    return sorted(_NAMESPACES.keys())


def remove_namespace(namespace: str) -> bool:
    """Remove an entire namespace. Returns True if removed."""
    if namespace in _NAMESPACES:
        del _NAMESPACES[namespace]
        return True
    return False


def get_namespace_copy(namespace: str) -> dict[str, Any]:
    """Return a shallow copy of a namespace's components."""
    return dict(_NAMESPACES.get(namespace, {}))


def component_exists_ns(namespace: str, name: str) -> bool:
    """Return True if a namespaced component exists."""
    return namespace in _NAMESPACES and name in _NAMESPACES[namespace]


# ============================================================================
# Section 3 — Typed registry wrappers
# ============================================================================

from typing import Type, cast

T = TypeVar("T")

class TypedRegistry(Generic[T]):
    """A type-safe registry wrapper around ``_THINKING_REGISTRY``.

    All registered values are expected to be instances of ``T``.
    """

    def __init__(self, component_type: Type[T]) -> None:
        self._component_type = component_type
        self._prefix = f"{component_type.__module__}.{component_type.__name__}::"

    def register(self, name: str, component: T) -> None:
        """Register a typed component."""
        if not isinstance(component, self._component_type):
            raise TypeError(
                f"Expected {self._component_type.__name__}, "
                f"got {type(component).__name__}"
            )
        _THINKING_REGISTRY[self._prefix + name] = component

    def get(self, name: str) -> Optional[T]:
        """Get a typed component by name."""
        return cast(
            Optional[T], _THINKING_REGISTRY.get(self._prefix + name)
        )

    def list(self) -> list[str]:
        """List registered component names (without prefix)."""
        prefix = self._prefix
        return sorted(
            key[len(prefix):]
            for key in _THINKING_REGISTRY
            if key.startswith(prefix)
        )

    def has(self, name: str) -> bool:
        """Check if a typed component exists."""
        return (self._prefix + name) in _THINKING_REGISTRY

    def remove(self, name: str) -> bool:
        """Remove a typed component. Returns True if removed."""
        key = self._prefix + name
        if key in _THINKING_REGISTRY:
            del _THINKING_REGISTRY[key]
            return True
        return False

    def clear(self) -> None:
        """Clear all typed components of this type."""
        prefix = self._prefix
        keys = [k for k in _THINKING_REGISTRY if k.startswith(prefix)]
        for k in keys:
            del _THINKING_REGISTRY[k]

    def copy(self) -> dict[str, T]:
        """Return a copy of all typed components."""
        prefix = self._prefix
        return cast(
            dict[str, T],
            {
                k[len(prefix):]: v
                for k, v in _THINKING_REGISTRY.items()
                if k.startswith(prefix)
            },
        )


def create_typed_registry(component_type: Type[T]) -> TypedRegistry[T]:
    """Create a typed registry for the given component type."""
    return TypedRegistry(component_type)


# ============================================================================
# Section 4 — Component lifecycle events
# ============================================================================

_CALLBACKS: dict[str, list[Any]] = {
    "register": [],
    "get": [],
    "remove": [],
    "clear": [],
}


def on_component_register(callback: Any) -> None:
    """Register a callback fired when a component is registered."""
    _CALLBACKS["register"].append(callback)


def on_component_get(callback: Any) -> None:
    """Register a callback fired when a component is retrieved."""
    _CALLBACKS["get"].append(callback)


def on_component_remove(callback: Any) -> None:
    """Register a callback fired when a component is removed."""
    _CALLBACKS["remove"].append(callback)


def on_component_clear(callback: Any) -> None:
    """Register a callback fired when the registry is cleared."""
    _CALLBACKS["clear"].append(callback)


def _fire(event: str, name: str, component: Any = None) -> None:
    for cb in _CALLBACKS.get(event, []):
        try:
            cb(name, component)
        except Exception:
            pass


# Wrap original functions to fire events
_original_register = register_thinking_component
_original_get = get_thinking_component
_original_remove = remove_thinking_component
_original_clear = clear_thinking_registry


def register_thinking_component(name: str, component: Any) -> None:
    """Register a component under ``name`` (with event notification)."""
    _original_register(name, component)
    _fire("register", name, component)


def get_thinking_component(name: str) -> Optional[Any]:
    """Return the component registered under ``name`` (with event notification)."""
    _fire("get", name)
    return _original_get(name)


def remove_thinking_component(name: str) -> bool:
    """Remove the component registered under ``name`` (with event notification)."""
    result = _original_remove(name)
    if result:
        _fire("remove", name)
    return result


def clear_thinking_registry() -> None:
    """Remove all components from the registry (with event notification)."""
    _original_clear()
    _fire("clear", "*")


# ============================================================================
# Section 5 — Component validation and introspection
# ============================================================================


def validate_component_name(name: str) -> None:
    """Validate that a component name is acceptable.

    Raises ValueError if the name is empty or contains invalid characters.
    """
    if not name or not isinstance(name, str):
        raise ValueError("component name must be a non-empty string")
    if "/" in name or "\\" in name or "\0" in name:
        raise ValueError(
            "component name must not contain /, \\\\, or null characters"
        )


def get_component_type(name: str) -> Optional[str]:
    """Return the type name of a registered component, or None."""
    component = _THINKING_REGISTRY.get(name)
    if component is None:
        return None
    return type(component).__name__


def get_component_module(name: str) -> Optional[str]:
    """Return the module name of a registered component, or None."""
    component = _THINKING_REGISTRY.get(name)
    if component is None:
        return None
    return getattr(type(component), "__module__", None)


def find_components_by_type(
    component_type: type,
) -> list[str]:
    """Find all registered component names whose type matches."""
    matches: list[str] = []
    for name, component in _THINKING_REGISTRY.items():
        if isinstance(component, component_type):
            matches.append(name)
    return sorted(matches)


def find_components_by_module(
    module_name: str,
) -> list[str]:
    """Find all registered component names from a given module."""
    matches: list[str] = []
    for name, component in _THINKING_REGISTRY.items():
        comp_module = getattr(type(component), "__module__", None)
        if comp_module == module_name:
            matches.append(name)
    return sorted(matches)


# ============================================================================
# Section 6 — Registry persistence (serialisation helpers)
# ============================================================================


def serialize_registry() -> str:
    """Serialise the registry to a JSON string.

    Only components that are JSON-serialisable are included.
    """
    serialisable: dict[str, Any] = {}
    for name, component in _THINKING_REGISTRY.items():
        try:
            json.dumps(component)
            serialisable[name] = component
        except (TypeError, ValueError):
            serialisable[name] = f"<non-serialisable: {type(component).__name__}>"
    return json.dumps(serialisable, indent=2, default=str)


def deserialize_registry(json_str: str) -> int:
    """Deserialise a JSON string into the registry.

    Returns the number of components loaded.
    """
    data = json.loads(json_str)
    count = 0
    for name, component in data.items():
        _THINKING_REGISTRY[name] = component
        count += 1
    return count


# ============================================================================
# Section 7 — Registry statistics and diagnostics
# ============================================================================


def get_registry_stats() -> dict[str, Any]:
    """Return detailed statistics about the registry."""
    type_counts: dict[str, int] = {}
    for component in _THINKING_REGISTRY.values():
        tname = type(component).__name__
        type_counts[tname] = type_counts.get(tname, 0) + 1
    return {
        "total_components": len(_THINKING_REGISTRY),
        "namespaces": len(_NAMESPACES),
        "namespace_sizes": {
            ns: len(comps) for ns, comps in _NAMESPACES.items()
        },
        "type_counts": type_counts,
        "callbacks_registered": {
            event: len(cbs) for event, cbs in _CALLBACKS.items()
        },
    }


def get_registry_health() -> dict[str, Any]:
    """Return a health-check summary for the registry."""
    return {
        "healthy": True,
        "total_components": len(_THINKING_REGISTRY),
        "total_namespaces": len(_NAMESPACES),
        "serialisable_components": sum(
            1 for c in _THINKING_REGISTRY.values()
            if _is_json_serialisable(c)
        ),
    }


def _is_json_serialisable(obj: Any) -> bool:
    try:
        json.dumps(obj)
        return True
    except (TypeError, ValueError):
        return False


# ============================================================================
# Section 8 — Typed convenience registries
# ============================================================================

_strategy_registry_typed = create_typed_registry(object)
_controller_registry_typed = create_typed_registry(object)
_validator_registry_typed = create_typed_registry(object)


def get_typed_strategy_registry() -> TypedRegistry[Any]:
    """Return the typed strategy registry."""
    return _strategy_registry_typed


def get_typed_controller_registry() -> TypedRegistry[Any]:
    """Return the typed controller registry."""
    return _controller_registry_typed


def get_typed_validator_registry() -> TypedRegistry[Any]:
    """Return the typed validator registry."""
    return _validator_registry_typed


__all__ += [
    # Section 2 — Namespaced
    "register_thinking_component_ns",
    "get_thinking_component_ns",
    "list_thinking_components_ns",
    "clear_thinking_namespace",
    "list_namespaces",
    "remove_namespace",
    "get_namespace_copy",
    "component_exists_ns",
    # Section 3 — Typed registry
    "TypedRegistry",
    "create_typed_registry",
    # Section 4 — Component lifecycle events
    "on_component_register",
    "on_component_get",
    "on_component_remove",
    "on_component_clear",
    # Section 5 — Validation and introspection
    "validate_component_name",
    "get_component_type",
    "get_component_module",
    "find_components_by_type",
    "find_components_by_module",
    # Section 6 — Persistence
    "serialize_registry",
    "deserialize_registry",
    # Section 7 — Statistics and diagnostics
    "get_registry_stats",
    "get_registry_health",
    # Section 8 — Typed convenience registries
    "get_typed_strategy_registry",
    "get_typed_controller_registry",
    "get_typed_validator_registry",
]
