import importlib
import sys
import types
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from app.LLM_client.dto import IntentResponse, CourseResponseDTO, OrderResponseDTO
from app.data import user_session_cache as cache

# Keep tests offline and independent of API credentials.
client = types.ModuleType('app.LLM_client.client')
client.intent_classifier = client.course_response_parser = client.order_response_parser = None
with patch.dict(sys.modules, {'app.LLM_client.client': client}):
    services = importlib.import_module('app.LLM_client.services')


class StagedResponseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cache.session.clear()
        cache.orders_by_user.clear()
        self.calls = []

    def model(self, name, result):
        async def respond(prompt):
            self.calls.append((name, prompt.to_messages()))
            if isinstance(result, Exception):
                raise result
            return result
        return RunnableLambda(respond)

    async def run_request(self, classification, course=None, order=None, message='test'):
        with patch.multiple(services,
                            intent_classifier=self.model('intent', classification),
                            course_response_parser=self.model('course', course),
                            order_response_parser=self.model('order', order)):
            reply = await services.generate_response(message, 'chat', 'user')
        self.assertEqual(cache.get_history('chat')[-1].content, reply)
        return reply

    async def test_resolved_course_skips_parser(self):
        reply = await self.run_request(IntentResponse(intent='course_info', course_ids=['C001'], reply='Here you go.'))
        self.assertIn('Here you go.', reply)
        self.assertIn('Python Fundamentals', reply)
        self.assertIn('BDT 1500', reply)
        self.assertEqual([name for name, _ in self.calls], ['intent'])

    async def test_topic_resolution_and_history(self):
        cache.append_message('chat', 'Tell me about programming', 'human')
        reply = await self.run_request(IntentResponse(intent='course_info', query_type='topic'),
                                       course=CourseResponseDTO(course_ids=['C001', 'C006'], reply='These match.'),
                                       message='Show those courses')
        self.assertIn('Data Structures and Algorithms', reply)
        self.assertEqual([name for name, _ in self.calls], ['intent', 'course'])
        for _, messages in self.calls:
            self.assertEqual(sum(m.content == 'Show those courses' for m in messages), 1)
            self.assertTrue(any(m.content == 'Tell me about programming' for m in messages))

    async def test_unresolved_course_requests_clarification(self):
        reply = await self.run_request(IntentResponse(intent='course_info'),
                                       course=CourseResponseDTO(reply='Which Python course?'))
        self.assertEqual(reply, 'Which Python course?')

    async def test_missing_catalog_course_returns_not_found(self):
        reply = await self.run_request(IntentResponse(
            intent='course_info', course_ids=['C001', 'missing']))
        self.assertEqual(reply, services.PrefixedResponses.CourseInfoNotFoundResponse.value)

    async def test_order_details_use_cached_price_and_quantity(self):
        cache.add_order('user', cache.OrderModel(
            course_id='missing', unit_price=123, quantity=2, order_id='stored'))
        reply = await self.run_request(IntentResponse(intent='order_info', order_ids=['stored']))
        self.assertIn('Unknown course', reply)
        self.assertIn('Unit price: BDT 123.00', reply)
        self.assertIn('Quantity: 2', reply)
        self.assertIn('Line total: BDT 246.00', reply)

    async def test_null_model_response_is_handled(self):
        with self.assertLogs(services.logger, level='ERROR'):
            reply = await self.run_request(None)
        self.assertEqual(reply, services.ERROR_REPLY)

    async def test_place_order_resolves_courses_and_preserves_quantity(self):
        reply = await self.run_request(IntentResponse(intent='place_order'), course=CourseResponseDTO(
            course_ids=['C001']), message='Order Python quantity 3')
        order = cache.get_orders('user')[0]
        self.assertEqual(order.quantity, 3)
        self.assertEqual(order.price, 4500)
        self.assertIn(order.order_id, reply)

    async def test_invalid_batch_does_not_place_partial_order(self):
        await self.run_request(IntentResponse(intent='place_order', course_ids=['C001', 'C014']))
        self.assertEqual(cache.get_orders('user'), [])

    async def test_order_info_resolves_only_selected_order(self):
        cache.add_order('user', cache.OrderModel(course_id='C001', unit_price=1500, order_id='one'))
        cache.add_order('user', cache.OrderModel(course_id='C002', unit_price=2000, order_id='two'))
        reply = await self.run_request(IntentResponse(intent='order_info'),
                                       order=OrderResponseDTO(order_ids=['two'], reply='Your selected order.'))
        self.assertIn('Web Development Basics', reply)
        self.assertNotIn('Python Fundamentals', reply)
        self.assertEqual([name for name, _ in self.calls], ['intent', 'order'])

    async def test_resolved_modification_skips_parser(self):
        order = cache.OrderModel(course_id='C001', unit_price=1500, order_id='one')
        cache.add_order('user', order)
        await self.run_request(IntentResponse(intent='modify_order', order_ids=['one']),
                               message='Update one quantity 4')
        self.assertEqual(order.quantity, 4)
        self.assertEqual([name for name, _ in self.calls], ['intent'])

    async def test_missing_quantity_does_not_modify_order(self):
        order = cache.OrderModel(course_id='C001', unit_price=1500, quantity=3, order_id='one')
        cache.add_order('user', order)
        reply = await self.run_request(IntentResponse(intent='modify_order', order_ids=['one']))
        self.assertEqual(order.quantity, 3)
        self.assertIn('new quantity', reply)

    async def test_ambiguous_cancel_does_not_cancel_all(self):
        order = cache.OrderModel(course_id='C001', unit_price=1500)
        cache.add_order('user', order)
        reply = await self.run_request(IntentResponse(intent='cancel_order'),
                                       order=OrderResponseDTO(reply='Which order should I cancel?'))
        self.assertEqual(order.order_status, 'pending')
        self.assertEqual(reply, 'Which order should I cancel?')

    async def test_foreign_order_prevents_entire_batch_update(self):
        own = cache.OrderModel(course_id='C001', unit_price=1500, order_id='own')
        foreign = cache.OrderModel(course_id='C002', unit_price=2000, order_id='foreign')
        cache.add_order('user', own)
        cache.add_order('other-user', foreign)
        await self.run_request(IntentResponse(intent='confirm_order', order_ids=['own', 'foreign']))
        self.assertEqual(own.order_status, 'pending')
        self.assertEqual(foreign.order_status, 'pending')

    async def test_confirm_and_cancel_resolved_orders(self):
        for intent, status in [('confirm_order', 'confirmed'), ('cancel_order', 'cancelled')]:
            order = cache.OrderModel(course_id='C001', unit_price=1500, order_id=intent)
            cache.add_order('user', order)
            reply = await self.run_request(IntentResponse(intent=intent, order_ids=[intent]))
            self.assertEqual(order.order_status, status)
            self.assertIn(status, reply)

    async def test_non_resolving_intents_skip_parsers(self):
        for intent in ['general', 'advice', 'rated_R', 'unknown']:
            self.calls.clear()
            reply = await self.run_request(IntentResponse(intent=intent, reply='Hello'))
            self.assertTrue(reply)
            self.assertEqual([name for name, _ in self.calls], ['intent'])

    async def test_model_failure_is_cached(self):
        with self.assertLogs(services.logger, level='ERROR'):
            reply = await self.run_request(RuntimeError('offline'))
        self.assertEqual(reply, services.ERROR_REPLY)


if __name__ == '__main__':
    unittest.main()
